import numpy as np
import plotly.graph_objects as go
from ngapp.app import App
from ngapp.components import *
from ngapp.observable import Observable, bind, observable_batch

from .data import (
    REQUIRED_COLUMNS,
    RUN_FORMATS,
    parse_run_file,
    parse_steady_state_csv,
)
from .fitting import fit_hr_model
from .models import (
    drift_asymptote,
    drift_rate_bpm,
    drift_reserve_factor,
    drift_response,
    exponential,
    h_inf_linear,
    h_inf_linear_capped,
    h_inf_saturating,
    hr_error_metrics,
    simulate_piecewise,
    simulate_slow,
)
from .parameters import PARAMS, Parameters
from .richtext import RichText
from .sessions import (
    COOLDOWN_MIN,
    COOLDOWN_PACE,
    RECOVERY_MIN,
    RECOVERY_PACE,
    WARMUP_MIN,
    WARMUP_PACE,
    WORK_MIN,
    WORK_PACE,
    WORK_REPS,
    interval_segments,
)
from .units import (
    beta_to_si,
    bpm_to_hz,
    hz_to_bpm,
    k_linear_to_si,
    k_sat_to_si,
    k_to_metres_per_excess_beat,
    min_to_s,
    pace_to_v,
    s_to_min,
)


_TEXT_STYLE = "width: 100%; max-width: 1100px; text-align: left"
_ROW_STYLE = "width: 100%; max-width: 1100px; gap: 24px; align-items: flex-start"
_PARAM_COL_STYLE = "flex: 0 0 250px; min-width: 220px"
_PANEL_COL_STYLE = "flex: 1 1 320px; min-width: 0"
_TABS_STYLE = "width: 100%; max-width: 1100px; text-align: left"
_GROUP_STYLE = "font-weight: 600; margin-top: 14px; margin-bottom: 2px"


def _param_input(label, observable):
    widget = NumberInput(
        ui_label=label,
        ui_model_value=observable.value,
        ui_debounce=300,
        ui_dense=True,
        ui_outlined=True,
        ui_style="width: 100%",
    )
    bind(observable, widget)
    return widget


def _example_run_csv() -> str:
    """Read the bundled example run from the package."""
    try:
        from importlib.resources import files

        return (
            files(__package__) / "examples" / "interval_session.csv"
        ).read_text(encoding="utf-8")
    except Exception:
        import pkgutil

        payload = pkgutil.get_data(
            __package__, "examples/interval_session.csv"
        )
        if payload is None:
            raise
        return payload.decode("utf-8")


def _fmt_pace_short(pace):
    """Format a pace in min/km as mm:ss (without the unit)."""
    minutes = int(pace)
    seconds = int(round((pace - minutes) * 60.0))
    if seconds == 60:
        minutes += 1
        seconds = 0
    return f"{minutes}:{seconds:02d}"


def _fmt_pace(pace):
    """Format a pace in min/km as mm:ss/km."""
    return f"{_fmt_pace_short(pace)}/km"


def _nice_ticks(lo, hi, target=7):
    """Ticks with a 1/2/2.5/5 * 10^k step covering [lo, hi]."""
    span = hi - lo
    if span <= 0:
        return np.array([lo])
    raw = span / max(target - 1, 1)
    magnitude = 10.0 ** np.floor(np.log10(raw))
    for multiplier in (1.0, 2.0, 2.5, 5.0, 10.0):
        step = multiplier * magnitude
        if step >= raw:
            break
    start = np.ceil(lo / step) * step
    return np.arange(start, hi + 0.5 * step, step)


def _add_cumulative_distance_axis(fig, times_min, distances_km):
    """Add a top x-axis with cumulative distance for a time profile.

    ``times_min`` and ``distances_km`` must be increasing arrays of equal
    length.  Distance ticks are placed at the time at which that distance was
    covered.
    """
    times = np.asarray(times_min, dtype=float)
    distances = np.asarray(distances_km, dtype=float)
    if times.size < 2 or distances[-1] <= 0:
        return
    dist = _nice_ticks(0.0, float(distances[-1]))
    dist = dist[dist <= distances[-1] + 1e-9]
    if dist.size == 0:
        dist = np.array([0.0, float(distances[-1])])
    tickvals = np.interp(dist, distances, times)
    # Plotly only renders a secondary axis when a trace references it.
    fig.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="lines",
            xaxis="x2",
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.update_layout(
        xaxis2={
            "overlaying": "x",
            "side": "top",
            "title": "distance (km)",
            "tickvals": tickvals,
            "ticktext": [f"{d:g}" for d in dist],
            "range": [times[0], times[-1]],
            "showgrid": False,
            "zeroline": False,
        }
    )


def _add_distance_axis(fig, v, T_end):
    """Add a top x-axis with the distance (km) covered at constant speed.

    ``v`` is in m/s and ``T_end`` in min; the primary x-axis is time in min.
    """
    total_km = v * min_to_s(T_end) / 1000.0
    if total_km <= 0:
        return
    _add_cumulative_distance_axis(fig, [0.0, T_end], [0.0, total_km])


def _add_speed_axis(fig, speed_lo, speed_hi, tickvals, ticktext):
    """Add a top x-axis with speed labels for a speed-scaled x-axis.

    The bottom axis is also linear in speed, but its labels show pace; this
    top axis shows the underlying speed values at the same positions.
    """
    # Plotly only renders a secondary axis when a trace references it.
    fig.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="lines",
            xaxis="x2",
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.update_layout(
        xaxis2={
            "overlaying": "x",
            "side": "top",
            "title": "speed (km/h)",
            "tickvals": tickvals,
            "ticktext": ticktext,
            "range": [speed_lo, speed_hi],
            "showgrid": False,
            "zeroline": False,
        }
    )


_INTRO = (
    r"We model the heart-rate response $H(t)$ with the linear first-order "
    r"ODE "
    r"$$\partial_t H(t) = \tau^{-1}\left(H_\infty(t, v, \dots) - H(t)\right),$$"
    r"where $H_\infty$ is the asymptotic heart rate for the current speed "
    r"$v$, possibly depending on time and other parameters, and $\tau$ is "
    r"the response time constant. The tabs build $H_\infty$ in different "
    r"ways: steady state shows the equilibrium $H = H_\infty(v)$; free "
    r"$H_\infty$ isolates the transient response; pace-driven uses "
    r"$H_\infty = \min(H_\mathrm{max}, H_\mathrm{rest} + "
    r"k_\mathrm{linear}v)$; cardiac drift adds a linear term $\beta t$; and "
    r"slow component replaces it with a pace-gated drift state that has its "
    r"own time constant. All tabs share the sidebar values, so changing a "
    r"parameter in one model carries over to the others. The model is "
    r"evaluated in SI units (Hz, m/s, s), while the inputs and plots use the "
    r"units runners think in: heart rate in bpm, pace in min/km, time in min "
    r"and distance in km."
)

_INTRO_MORE = (
    r"The heart-rate inputs have different meanings. $H_\mathrm{start}$ is "
    r"the heart rate at the beginning of the run; in data mode it is set to "
    r"the first measured value. $H_\mathrm{rest}$ is the zero-speed "
    r"intercept of the linear pace relation, not a measured resting heart "
    r"rate: the data sit at running speeds, so the intercept is an "
    r"extrapolation and should be fixed when a measurement is available. "
    r"$H_\mathrm{max}$ is the ceiling used by the dynamic tabs: their "
    r"asymptotes are capped there, and fits exclude samples above "
    r"$0.92\,H_\mathrm{max}$ because the linear relation is not valid at "
    r"the ceiling. The steady-state tab shows the uncapped linear line for "
    r"comparison. The slope has two "
    r"equivalent readings: $k_\mathrm{linear}$ in bpm per km/h, or "
    r"$d = 16.667/k_\mathrm{linear}$ metres per excess heartbeat "
    r"(equivalently $60\,k_\mathrm{linear}$ excess beats per km). A data "
    r"mode accepts a CSV or FIT run, or the built-in example interval run, "
    r"uses the recorded or available grade-adjusted pace, and reports RMSE, "
    r"MAE and bias (model minus actual). The fit button estimates the active model's parameters on "
    r"that run. The overall assumption is that the runner can hold the "
    r"prescribed paces; fatigue enters only through the drift models."
)

_STEADY_MODEL = (
    r"At a fixed pace the ODE settles at $H = H_\infty(v)$, which is what "
    r"this tab plots. Two shapes are compared: the linear relation "
    r"$$H_\infty = H_\mathrm{rest} + k_\mathrm{linear}\,v$$"
    r"and the saturating variant "
    r"$$H_\infty = H_\mathrm{rest} + (H_\mathrm{max} - H_\mathrm{rest})"
    r"\left(1 - e^{-k_\mathrm{sat}\,v}\right),$$"
    r"with $v$ in km/h. The x-axis is linear in speed and the bottom labels "
    r"show pace, so the linear model is a straight line; the vertical dotted "
    r"line marks the sidebar pace. The saturating form behaves better at low "
    r"speed and near $H_\mathrm{max}$, while the dynamic tabs use the capped "
    r"linear form; the linear line here is drawn uncapped for comparison. A "
    r"steady-state CSV, one pace and heart rate per row, can be overlaid. "
    r"This equilibrium identifies neither $\tau$ nor $H_\mathrm{start}$."
)

_FREE_MODEL = (
    r"Take $H_\infty$ as a free target and a constant pace. The ODE then has "
    r"the analytic solution "
    r"$$H(t) = H_\infty - (H_\infty - H_\mathrm{start})\,e^{-t/\tau},$$"
    r"so the heart rate approaches the target exponentially with time "
    r"constant $\tau$. This tab isolates the dynamics: it shows how fast the "
    r"response is and where it starts, without committing to a pace relation. "
    r"The target and the duration are set in the sidebar."
)

_PACE_MODEL = (
    r"At a constant pace $p$ the speed is $v = 60/p$ km/h, and the asymptote "
    r"is "
    r"$$H_\infty = \min\left(H_\mathrm{max},\, H_\mathrm{rest} + "
    r"k_\mathrm{linear}\,v\right).$$"
    r"The response is the same exponential solution "
    r"$$H(t) = H_\infty - (H_\infty - H_\mathrm{start})\,e^{-t/\tau}.$$"
    r"The rise is linear in speed until $H_\mathrm{max}$ caps it. "
    r"$H_\mathrm{rest}$ is the extrapolated zero-speed intercept described "
    r"above, and the slope can be read as $d = 16.667/k_\mathrm{linear}$ "
    r"metres per excess heartbeat. The run-type selector switches between a "
    r"steady run at the sidebar pace, the fixed interval session, and an "
    r"uploaded real-world run. In data mode the model follows the recorded "
    r"or grade-adjusted pace profile and is compared with the actual heart "
    r"rate; the pace profile is on the right axis and the cumulative "
    r"distance on the top axis. The fit estimates $H_\mathrm{rest}$, "
    r"$k_\mathrm{linear}$ and $\tau$; $H_\mathrm{start}$ stays at the run's "
    r"first value and samples above $0.92\,H_\mathrm{max}$ are excluded."
)

_DRIFT_MODEL = (
    r"Over a long run the heart rate tends to creep upwards even at a "
    r"constant pace, a phenomenon known as cardiac drift. This tab lets the "
    r"asymptote grow linearly in time on top of the linear pace relation: "
    r"$$H_\infty^{\mathrm{drift}}(t) = A + \beta t, \qquad A = "
    r"H_\mathrm{rest} + k_\mathrm{linear}\,v,$$"
    r"where $\beta$ is the drift rate in bpm/min. The ODE has the closed-form "
    r"solution "
    r"$$H(t) = A + \beta(t - \tau) + \left(H_\mathrm{start} - A + \beta\tau"
    r"\right)e^{-t/\tau}.$$"
    r"The solid curve is $H(t)$ and the dashed curve is the drifting "
    r"asymptote, capped at $H_\mathrm{max}$. The drift is unbounded in time, "
    r"which is why the slow-component tab replaces it with a saturating, "
    r"pace-gated drift state. The run-type selector offers the same steady, "
    r"interval and data modes; the fit estimates $H_\mathrm{rest}$, "
    r"$k_\mathrm{linear}$, $\tau$ and $\beta$."
)

_SLOW_MODEL = (
    r"This model separates a fast heart-rate response from a slow drift state "
    r"$D$: "
    r"$$\partial_t D = b(v) - D/\tau_d, \qquad b(v) = b_\mathrm{slope}"
    r"\max(0, v - v_0),$$"
    r"$$\partial_t H = \tau^{-1}\left(A + D - H\right), \qquad A = \min"
    r"\left(H_\mathrm{max},\, H_\mathrm{rest} + k_\mathrm{linear}\,v\right).$$"
    r"$\tau_d$ is the slow time constant in minutes, $b_\mathrm{slope}$ the "
    r"drift rate in bpm/min per km/h, and $v_0$ the pace threshold below "
    r"which no drift accumulates. At a constant pace $D$ saturates at "
    r"$b(v)\tau_d$, so the asymptote $A + D$ settles instead of growing "
    r"without bound; in intervals drift builds during work and decays during "
    r"recovery whenever the pace is below $v_0$. Setting $v_0 = 0$ makes "
    r"drift proportional to speed, and $b_\mathrm{slope} = 0$ recovers the "
    r"pace-driven model. Above $0.92\,H_\mathrm{max}$ the drift rate is "
    r"scaled down so it vanishes at the ceiling, and the total asymptote is "
    r"capped at $H_\mathrm{max}$. The solid curve is $H(t)$, the dashed "
    r"curve is the drifting asymptote, and the dotted curve is $D$. The data "
    r"fit estimates $H_\mathrm{rest}$, $k_\mathrm{linear}$, $\tau$ and "
    r"$b_\mathrm{slope}$; $\tau_d$ and $v_0$ stay at their sidebar values. "
    r"The slope has the same metres-per-excess-heartbeat reading."
)



class TheRunningModel(App):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.title = Heading(
            "Modelling Heart Rate Response", ui_style="margin-bottom: 8px"
        )
        self.params = Parameters()
        self.active_tab = Observable("steady", "active_tab")
        self.pace_mode = Observable("steady", "pace_mode")
        self.drift_mode = Observable("steady", "drift_mode")
        self.slow_mode = Observable("steady", "slow_mode")
        self.use_gap = Observable(False, "use_gap")
        self.data = None
        self.pace_data = None
        self.show_data = Observable(True, "show_data")
        self.data_status = Div("No data loaded.", ui_class="text-caption")

        self.plot_steady = PlotlyComponent(id="plot_steady").on_mounted(
            self.draw_steady
        )
        self.plot_free = PlotlyComponent(id="plot_free").on_mounted(self.draw_free)
        self.plot_pace = PlotlyComponent(id="plot_pace").on_mounted(self.draw_pace)
        self.plot_drift = PlotlyComponent(id="plot_drift").on_mounted(
            self.draw_drift
        )
        self.plot_slow = PlotlyComponent(id="plot_slow").on_mounted(
            self.draw_slow
        )

        for observable in self.params.by_key.values():
            observable.on_change(self._on_parameter_change)
        self.show_data.on_change(self._on_parameter_change)

        self.data_upload = FileUpload(
            id="steady_state_data",
            ui_label="Steady-state CSV",
            ui_hint=f"columns: {REQUIRED_COLUMNS}",
            ui_accept=".csv,text/csv",
            ui_dense=True,
            ui_outlined=True,
            ui_clearable=True,
            ui_bottom_slots=True,
            ui_style="width: 100%",
        )
        self.data_upload.on_upload_complete(self._on_data_uploaded)
        self.data_upload.on_clear(self._on_data_cleared)
        self.show_data_widget = QCheckbox(
            "show data", ui_model_value=self.show_data.value, ui_dense=True
        )
        bind(self.show_data, self.show_data_widget)
        self.steady_data_group = Div(
            Div("Real-world data", ui_style=_GROUP_STYLE),
            self.data_upload,
            self.show_data_widget,
            self.data_status,
            ui_style="width: 100%",
        )

        self.pace_data_upload = FileUpload(
            id="pace_run_data",
            ui_label="Real-world run file",
            ui_hint="CSV or FIT",
            ui_accept=".csv,.fit,text/csv",
            ui_dense=True,
            ui_outlined=True,
            ui_clearable=True,
            ui_bottom_slots=True,
            ui_style="width: 100%",
        )
        self.pace_data_upload.on_upload_complete(self._on_pace_data_uploaded)
        self.pace_data_upload.on_clear(self._on_pace_data_cleared)
        self.pace_example_button = QBtn(
            ui_label="Load example run",
            ui_no_caps=True,
            ui_outline=True,
            ui_color="secondary",
            ui_dense=True,
        )
        self.pace_example_button.on_click(self._load_example_run)
        self.pace_data_status = Div("No run loaded.", ui_class="text-caption")
        self.pace_gap_widget = QCheckbox(
            "grade-adjusted pace",
            ui_model_value=False,
            ui_dense=True,
            ui_disable=True,
        )
        bind(self.use_gap, self.pace_gap_widget)
        self.pace_fit_button = QBtn(
            ui_label="Fit parameters",
            ui_no_caps=True,
            ui_outline=True,
            ui_color="primary",
            ui_dense=True,
            ui_disable=True,
        )
        self.pace_fit_button.on_click(self._fit_pace_model)
        self.pace_fit_status = Div("", ui_class="text-caption")
        self.pace_data_group = Div(
            Div("Real-world run", ui_style=_GROUP_STYLE),
            self.pace_data_upload,
            self.pace_example_button,
            self.pace_data_status,
            self.pace_gap_widget,
            self.pace_fit_button,
            self.pace_fit_status,
            ui_style="width: 100%",
        )

        self.drift_data_upload = FileUpload(
            id="drift_run_data",
            ui_label="Real-world run file",
            ui_hint="CSV or FIT",
            ui_accept=".csv,.fit,text/csv",
            ui_dense=True,
            ui_outlined=True,
            ui_clearable=True,
            ui_bottom_slots=True,
            ui_style="width: 100%",
        )
        self.drift_data_upload.on_upload_complete(self._on_drift_data_uploaded)
        self.drift_data_upload.on_clear(self._on_drift_data_cleared)
        self.drift_example_button = QBtn(
            ui_label="Load example run",
            ui_no_caps=True,
            ui_outline=True,
            ui_color="secondary",
            ui_dense=True,
        )
        self.drift_example_button.on_click(self._load_example_run)
        self.drift_data_status = Div("No run loaded.", ui_class="text-caption")
        self.drift_gap_widget = QCheckbox(
            "grade-adjusted pace",
            ui_model_value=False,
            ui_dense=True,
            ui_disable=True,
        )
        bind(self.use_gap, self.drift_gap_widget)
        self.drift_fit_button = QBtn(
            ui_label="Fit parameters",
            ui_no_caps=True,
            ui_outline=True,
            ui_color="primary",
            ui_dense=True,
            ui_disable=True,
        )
        self.drift_fit_button.on_click(self._fit_drift_model)
        self.drift_fit_status = Div("", ui_class="text-caption")
        self.drift_data_group = Div(
            Div("Real-world run", ui_style=_GROUP_STYLE),
            self.drift_data_upload,
            self.drift_example_button,
            self.drift_data_status,
            self.drift_gap_widget,
            self.drift_fit_button,
            self.drift_fit_status,
            ui_style="width: 100%",
        )

        self.slow_data_upload = FileUpload(
            id="slow_run_data",
            ui_label="Real-world run file",
            ui_hint="CSV or FIT",
            ui_accept=".csv,.fit,text/csv",
            ui_dense=True,
            ui_outlined=True,
            ui_clearable=True,
            ui_bottom_slots=True,
            ui_style="width: 100%",
        )
        self.slow_data_upload.on_upload_complete(self._on_slow_data_uploaded)
        self.slow_data_upload.on_clear(self._on_slow_data_cleared)
        self.slow_example_button = QBtn(
            ui_label="Load example run",
            ui_no_caps=True,
            ui_outline=True,
            ui_color="secondary",
            ui_dense=True,
        )
        self.slow_example_button.on_click(self._load_example_run)
        self.slow_data_status = Div("No run loaded.", ui_class="text-caption")
        self.slow_gap_widget = QCheckbox(
            "grade-adjusted pace",
            ui_model_value=False,
            ui_dense=True,
            ui_disable=True,
        )
        bind(self.use_gap, self.slow_gap_widget)
        self.slow_fit_button = QBtn(
            ui_label="Fit parameters",
            ui_no_caps=True,
            ui_outline=True,
            ui_color="primary",
            ui_dense=True,
            ui_disable=True,
        )
        self.slow_fit_button.on_click(self._fit_slow_model)
        self.slow_fit_status = Div("", ui_class="text-caption")
        self.slow_data_group = Div(
            Div("Real-world run", ui_style=_GROUP_STYLE),
            self.slow_data_upload,
            self.slow_example_button,
            self.slow_data_status,
            self.slow_gap_widget,
            self.slow_fit_button,
            self.slow_fit_status,
            ui_style="width: 100%",
        )

        self.pace_mode_toggle = QOptionGroup(
            ui_options=[
                {"label": "Steady", "value": "steady"},
                {"label": "Intervals", "value": "intervals"},
                {"label": "Data", "value": "data"},
            ],
            ui_model_value=self.pace_mode.value,
            ui_type="radio",
            ui_dense=True,
        )
        bind(self.pace_mode, self.pace_mode_toggle)
        self.pace_mode.on_change(self._on_pace_mode_change)
        self.pace_mode_note = Div("", ui_class="text-caption")
        self.pace_error = Div(
            "", ui_class="text-caption", ui_style="display: none"
        )
        self._update_pace_mode_note()
        self.pace_duration_group = self._param_group(
            "Pace and duration", ["pace", "t_end"]
        )
        self._update_pace_sidebar_visibility()

        self.drift_mode_toggle = QOptionGroup(
            ui_options=[
                {"label": "Steady", "value": "steady"},
                {"label": "Intervals", "value": "intervals"},
                {"label": "Data", "value": "data"},
            ],
            ui_model_value=self.drift_mode.value,
            ui_type="radio",
            ui_dense=True,
        )
        bind(self.drift_mode, self.drift_mode_toggle)
        self.drift_mode.on_change(self._on_drift_mode_change)
        self.drift_mode_note = Div("", ui_class="text-caption")
        self.drift_error = Div(
            "", ui_class="text-caption", ui_style="display: none"
        )
        self._update_drift_mode_note()
        self.drift_pace_duration_group = self._param_group(
            "Pace and duration", ["pace", "t_end"]
        )
        self._update_drift_sidebar_visibility()

        self.slow_mode_toggle = QOptionGroup(
            ui_options=[
                {"label": "Steady", "value": "steady"},
                {"label": "Intervals", "value": "intervals"},
                {"label": "Data", "value": "data"},
            ],
            ui_model_value=self.slow_mode.value,
            ui_type="radio",
            ui_dense=True,
        )
        bind(self.slow_mode, self.slow_mode_toggle)
        self.slow_mode.on_change(self._on_slow_mode_change)
        self.slow_mode_note = Div("", ui_class="text-caption")
        self.slow_error = Div(
            "", ui_class="text-caption", ui_style="display: none"
        )
        self._update_slow_mode_note()
        self.slow_pace_duration_group = self._param_group(
            "Pace and duration", ["pace", "t_end"]
        )
        self._update_slow_sidebar_visibility()
        self.use_gap.on_change(self._on_gap_change)

        self.tabs = QTabs(
            QTab(ui_name="steady", ui_label="Steady state"),
            QTab(ui_name="free", ui_label="Free H∞"),
            QTab(ui_name="pace", ui_label="Pace-driven"),
            QTab(ui_name="drift", ui_label="Cardiac drift"),
            QTab(ui_name="slow", ui_label="Slow component"),
            ui_model_value=self.active_tab.value,
            ui_align="left",
            ui_no_caps=True,
            ui_style=_TABS_STYLE,
        )
        self.panels = QTabPanels(
            QTabPanel(
                RichText(_STEADY_MODEL, ui_style=_TEXT_STYLE),
                self.plot_steady,
                ui_name="steady",
                ui_style="width: 100%",
            ),
            QTabPanel(
                RichText(_FREE_MODEL, ui_style=_TEXT_STYLE),
                self.plot_free,
                ui_name="free",
                ui_style="width: 100%",
            ),
            QTabPanel(
                RichText(_PACE_MODEL, ui_style=_TEXT_STYLE),
                Div(
                    self.pace_mode_note,
                    self.pace_error,
                    ui_style=(
                        "width: 100%; margin: 0 0 10px 0; display: flex;"
                        " flex-direction: column; gap: 4px"
                    ),
                ),
                self.plot_pace,
                ui_name="pace",
                ui_style="width: 100%",
            ),
            QTabPanel(
                RichText(_DRIFT_MODEL, ui_style=_TEXT_STYLE),
                Div(
                    self.drift_mode_note,
                    self.drift_error,
                    ui_style=(
                        "width: 100%; margin: 0 0 10px 0; display: flex;"
                        " flex-direction: column; gap: 4px"
                    ),
                ),
                self.plot_drift,
                ui_name="drift",
                ui_style="width: 100%",
            ),
            QTabPanel(
                RichText(_SLOW_MODEL, ui_style=_TEXT_STYLE),
                Div(
                    self.slow_mode_note,
                    self.slow_error,
                    ui_style=(
                        "width: 100%; margin: 0 0 10px 0; display: flex;"
                        " flex-direction: column; gap: 4px"
                    ),
                ),
                self.plot_slow,
                ui_name="slow",
                ui_style="width: 100%",
            ),
            ui_model_value=self.active_tab.value,
            ui_keep_alive=False,
            ui_style="width: 100%",
        )
        self.param_panels = QTabPanels(
            QTabPanel(
                self._param_group("Runner", ["h_rest"]),
                self._param_group("Pace", ["pace"]),
                self._param_group(
                    "Pace to heart rate", ["k_linear", "k_sat", "h_max"]
                ),
                self.steady_data_group,
                ui_name="steady",
                ui_style="width: 100%",
            ),
            QTabPanel(
                self._param_group("Runner", ["h_start"]),
                self._param_group("Free target", ["h_inf"]),
                self._param_group("Dynamics", ["tau"]),
                self._param_group("Duration", ["t_end"]),
                ui_name="free",
                ui_style="width: 100%",
            ),
            QTabPanel(
                Div(
                    Div("Run type", ui_style=_GROUP_STYLE),
                    self.pace_mode_toggle,
                    ui_style="width: 100%",
                ),
                self._param_group("Runner", ["h_start", "h_rest"]),
                self.pace_duration_group,
                self._param_group("Dynamics", ["tau"]),
                self._param_group("Pace to heart rate", ["k_linear", "h_max"]),
                self.pace_data_group,
                ui_name="pace",
                ui_style="width: 100%",
            ),
            QTabPanel(
                Div(
                    Div("Run type", ui_style=_GROUP_STYLE),
                    self.drift_mode_toggle,
                    ui_style="width: 100%",
                ),
                self._param_group("Runner", ["h_start", "h_rest"]),
                self.drift_pace_duration_group,
                self._param_group("Dynamics", ["tau", "beta"]),
                self._param_group("Pace to heart rate", ["k_linear", "h_max"]),
                self.drift_data_group,
                ui_name="drift",
                ui_style="width: 100%",
            ),
            QTabPanel(
                Div(
                    Div("Run type", ui_style=_GROUP_STYLE),
                    self.slow_mode_toggle,
                    ui_style="width: 100%",
                ),
                self._param_group("Runner", ["h_start", "h_rest"]),
                self.slow_pace_duration_group,
                self._param_group("Dynamics", ["tau", "tau_d"]),
                self._param_group("Slow drift", ["b_slope", "v0"]),
                self._param_group("Pace to heart rate", ["k_linear", "h_max"]),
                self.slow_data_group,
                ui_name="slow",
                ui_style="width: 100%",
            ),
            ui_model_value=self.active_tab.value,
            ui_keep_alive=False,
            ui_style="width: 100%",
        )
        bind(self.active_tab, self.tabs)
        bind(self.active_tab, self.panels)
        bind(self.active_tab, self.param_panels)
        self.active_tab.on_change(self._on_tab_change)

        param_panel = Col(self.param_panels, ui_style=_PARAM_COL_STYLE)

        self.component = Centered(
            self.title,
            RichText(_INTRO, ui_style=_TEXT_STYLE),
            RichText(
                _INTRO_MORE,
                ui_style=_TEXT_STYLE + "; margin-top: 8px",
            ),
            self.tabs,
            Row(
                param_panel,
                Col(self.panels, ui_style=_PANEL_COL_STYLE),
                ui_style=_ROW_STYLE,
            ),
            ui_style="padding-bottom: 60px",
        )

    # ------------------------------------------------------------------
    # redraw helpers

    def _param_group(self, title, keys):
        return Div(
            Div(title, ui_style=_GROUP_STYLE),
            *[
                _param_input(PARAMS[key].label, self.params[key])
                for key in keys
            ],
            ui_style="width: 100%",
        )

    def _on_parameter_change(self, *_args):
        self._clear_fit_statuses()
        self._update_pace_mode_note()
        self._update_drift_mode_note()
        self._update_slow_mode_note()
        self._draw_active()

    def _on_tab_change(self, *_args):
        self._draw_active()
        self._sync_gap_widgets()
        self.call_js(self._resize_plots_js)

    def _on_pace_mode_change(self, *_args):
        self._update_pace_mode_note()
        self._update_pace_sidebar_visibility()
        self._sync_gap_widgets()
        self._draw_active()

    def _on_drift_mode_change(self, *_args):
        self._update_drift_mode_note()
        self._update_drift_sidebar_visibility()
        self._sync_gap_widgets()
        self._draw_active()

    def _on_slow_mode_change(self, *_args):
        self._update_slow_mode_note()
        self._update_slow_sidebar_visibility()
        self._sync_gap_widgets()
        self._draw_active()

    def _on_gap_change(self, *_args):
        self._clear_fit_statuses()
        self._update_pace_mode_note()
        self._update_drift_mode_note()
        self._update_slow_mode_note()
        self._sync_gap_widgets()
        self._draw_active()

    def _set_fit_status(self, widget, text, *, error=False):
        widget.ui_children = [text] if text else []
        widget.ui_class = (
            "text-caption text-negative" if error else "text-caption"
        )

    def _clear_fit_statuses(self):
        self._set_fit_status(self.pace_fit_status, "")
        self._set_fit_status(self.drift_fit_status, "")
        self._set_fit_status(self.slow_fit_status, "")

    def _update_fit_buttons(self):
        has_data = self.pace_data is not None and self.pace_data.size >= 3
        self.pace_fit_button.ui_disable = not has_data
        self.drift_fit_button.ui_disable = not has_data
        self.slow_fit_button.ui_disable = not has_data

    def _sync_gap_widgets(self):
        value = bool(self.use_gap.value)
        for widget in (
            self.pace_gap_widget,
            self.drift_gap_widget,
            self.slow_gap_widget,
        ):
            if widget.ui_model_value != value:
                widget.ui_model_value = value

    def _pace_label(self):
        if (
            self.pace_data is not None
            and self.use_gap.value
            and self.pace_data.pace_grade_adjusted is not None
        ):
            if self.pace_data.gap_estimated:
                return "estimated grade-adjusted pace"
            return "grade-adjusted pace"
        return "recorded pace"

    def _pace_trace_name(self, data):
        if self.use_gap.value and data.pace_grade_adjusted is not None:
            return "GAP (estimated)" if data.gap_estimated else "GAP"
        return "data pace"

    def _update_gap_availability(self):
        has_gap = (
            self.pace_data is not None
            and self.pace_data.pace_grade_adjusted is not None
        )
        for widget in (
            self.pace_gap_widget,
            self.drift_gap_widget,
            self.slow_gap_widget,
        ):
            widget.ui_disable = not has_gap
        if not has_gap:
            self.use_gap.value = False

    def _update_drift_sidebar_visibility(self):
        mode = self.drift_mode.value
        self.drift_pace_duration_group.ui_style = (
            "width: 100%" if mode == "steady" else "width: 100%; display: none"
        )
        self.drift_data_group.ui_style = (
            "width: 100%" if mode == "data" else "width: 100%; display: none"
        )

    def _update_drift_mode_note(self):
        self._set_error(self.drift_error, "")
        if self.drift_mode.value == "data":
            if self.pace_data is None:
                text = (
                    f"Upload a run file with {RUN_FORMATS} in the sidebar "
                    f"to compare the drift model with a real run."
                )
            else:
                distance_text = (
                    f" and {self.pace_data.total_km:.2f} km"
                    if self.pace_data.total_km is not None
                    else ""
                )
                beta = self.params.value("beta")
                text = (
                    f"Real-world run: {self.pace_data.size} points over "
                    f"{self.pace_data.duration_min:.1f} min{distance_text}. "
                    f"The drift model uses {self._pace_label()} and "
                    f"beta={beta:g} bpm/min."
                )
        elif self.drift_mode.value == "intervals":
            beta = self.params.value("beta")
            text = (
                f"{WARMUP_MIN:g} min warm-up at {_fmt_pace(WARMUP_PACE)} · "
                f"{WORK_REPS} × {WORK_MIN:g} min at {_fmt_pace(WORK_PACE)} · "
                f"{WORK_REPS - 1} × {RECOVERY_MIN:g} min recovery at "
                f"{_fmt_pace(RECOVERY_PACE)} · "
                f"{COOLDOWN_MIN:g} min cool-down at "
                f"{_fmt_pace(COOLDOWN_PACE)}, with cardiac drift "
                f"beta={beta:g} bpm/min."
            )
        else:
            text = (
                "Steady run at the pace and duration selected in the sidebar, "
                "with cardiac drift."
            )
        self.drift_mode_note.ui_children = [text]

    def _update_slow_sidebar_visibility(self):
        mode = self.slow_mode.value
        self.slow_pace_duration_group.ui_style = (
            "width: 100%" if mode == "steady" else "width: 100%; display: none"
        )
        self.slow_data_group.ui_style = (
            "width: 100%" if mode == "data" else "width: 100%; display: none"
        )

    def _update_slow_mode_note(self):
        self._set_error(self.slow_error, "")
        tau_d = self.params.value("tau_d")
        b_slope = self.params.value("b_slope")
        v0 = self.params.value("v0")
        settings = (
            f"tau_d={tau_d:g} min, b_slope={b_slope:g} bpm/min per km/h, "
            f"v0={v0:g} km/h"
        )
        if self.slow_mode.value == "data":
            if self.pace_data is None:
                text = (
                    f"Upload a run file with {RUN_FORMATS} in the sidebar "
                    f"to compare the slow-component model with a real run."
                )
            else:
                distance_text = (
                    f" and {self.pace_data.total_km:.2f} km"
                    if self.pace_data.total_km is not None
                    else ""
                )
                text = (
                    f"Real-world run: {self.pace_data.size} points over "
                    f"{self.pace_data.duration_min:.1f} min{distance_text}. "
                    f"The model uses {self._pace_label()} with {settings}."
                )
        elif self.slow_mode.value == "intervals":
            text = (
                f"{WARMUP_MIN:g} min warm-up at {_fmt_pace(WARMUP_PACE)} · "
                f"{WORK_REPS} × {WORK_MIN:g} min at {_fmt_pace(WORK_PACE)} · "
                f"{WORK_REPS - 1} × {RECOVERY_MIN:g} min recovery at "
                f"{_fmt_pace(RECOVERY_PACE)} · "
                f"{COOLDOWN_MIN:g} min cool-down at "
                f"{_fmt_pace(COOLDOWN_PACE)}, with slow drift "
                f"({settings})."
            )
        else:
            text = (
                "Steady run at the pace and duration selected in the sidebar, "
                f"with slow drift ({settings})."
            )
        self.slow_mode_note.ui_children = [text]

    def _update_pace_sidebar_visibility(self):
        mode = self.pace_mode.value
        self.pace_duration_group.ui_style = (
            "width: 100%" if mode == "steady" else "width: 100%; display: none"
        )
        self.pace_data_group.ui_style = (
            "width: 100%" if mode == "data" else "width: 100%; display: none"
        )

    def _update_pace_mode_note(self):
        self._set_error(self.pace_error, "")
        if self.pace_mode.value == "intervals":
            text = (
                f"{WARMUP_MIN:g} min warm-up at {_fmt_pace(WARMUP_PACE)} · "
                f"{WORK_REPS} × {WORK_MIN:g} min at {_fmt_pace(WORK_PACE)} · "
                f"{WORK_REPS - 1} × {RECOVERY_MIN:g} min recovery at "
                f"{_fmt_pace(RECOVERY_PACE)} · "
                f"{COOLDOWN_MIN:g} min cool-down at "
                f"{_fmt_pace(COOLDOWN_PACE)}. The steady-run pace and "
                f"duration controls are hidden for intervals."
            )
        elif self.pace_mode.value == "data":
            if self.pace_data is None:
                text = (
                    f"Upload a run file with {RUN_FORMATS} in the sidebar "
                    f"to compare the model with a real run."
                )
            else:
                distance_text = (
                    f" and {self.pace_data.total_km:.2f} km"
                    if self.pace_data.total_km is not None
                    else ""
                )
                text = (
                    f"Real-world run: {self.pace_data.size} points over "
                    f"{self.pace_data.duration_min:.1f} min{distance_text}. "
                    f"The model starts at H_start and follows the uploaded "
                    f"{self._pace_label()}."
                )
        else:
            text = "Steady run at the pace and duration selected in the sidebar."
        self.pace_mode_note.ui_children = [text]

    def _draw_active(self):
        drawers = {
            "steady": self.draw_steady,
            "free": self.draw_free,
            "pace": self.draw_pace,
            "drift": self.draw_drift,
            "slow": self.draw_slow,
        }
        drawer = drawers.get(self.active_tab.value)
        if drawer is not None:
            drawer()

    def _resize_plots_js(self, js):
        event = js.document.createEvent("Event")
        event.initEvent("resize", True, True)
        js.window.dispatchEvent(event)

    # ------------------------------------------------------------------
    # data

    def _set_status(self, widget, text, *, error=False):
        widget.ui_children = [text]
        widget.ui_class = (
            "text-caption text-negative" if error else "text-caption"
        )

    def _set_error(self, widget, text):
        widget.ui_children = [text] if text else []
        widget.ui_style = "display: block" if text else "display: none"

    def _set_data_status(self, text, *, error=False):
        self._set_status(self.data_status, text, error=error)

    def _on_data_uploaded(self, *_args):
        payload = self.data_upload.file_data
        source = self.data_upload.filename or "uploaded CSV"
        if payload is None:
            return
        try:
            self.data = parse_steady_state_csv(payload, source=source)
        except ValueError as exc:
            self.data = None
            self._set_data_status(f"Could not load {source}: {exc}", error=True)
            self._draw_active()
            return
        self._set_data_status(
            f"Loaded {self.data.size} steady-state points from {source}."
        )
        self.show_data.value = True
        self._draw_active()

    def _on_data_cleared(self, *_args):
        self.data = None
        self._set_data_status("No data loaded.")
        self._draw_active()

    def _set_run_status(self, text, *, error=False):
        self._set_status(self.pace_data_status, text, error=error)
        self._set_status(self.drift_data_status, text, error=error)
        self._set_status(self.slow_data_status, text, error=error)

    def _on_pace_data_uploaded(self, *_args):
        self._load_run_upload(self.pace_data_upload)

    def _on_drift_data_uploaded(self, *_args):
        self._load_run_upload(self.drift_data_upload)

    def _on_slow_data_uploaded(self, *_args):
        self._load_run_upload(self.slow_data_upload)

    def _load_example_run(self, *_args):
        try:
            text = _example_run_csv()
        except Exception as exc:
            self._set_run_status(
                f"Could not load the example run: {exc}", error=True
            )
            return
        self._load_run_payload(
            text.encode("utf-8"), "example interval session"
        )

    def _load_run_upload(self, upload):
        payload = upload.file_data
        source = upload.filename or "uploaded CSV"
        if payload is None:
            return
        self._load_run_payload(payload, source)

    def _load_run_payload(self, payload, source):
        try:
            self.pace_data = parse_run_file(payload, source=source)
        except ValueError as exc:
            self.pace_data = None
            self._update_gap_availability()
            self._sync_gap_widgets()
            self._clear_fit_statuses()
            self._update_fit_buttons()
            self._set_run_status(
                f"Could not load {source}: {exc}", error=True
            )
            self._update_pace_mode_note()
            self._update_drift_mode_note()
            self._update_slow_mode_note()
            self._draw_active()
            return

        first_hr = float(self.pace_data.hr[0])
        if np.isfinite(first_hr) and first_hr > 0:
            self.params.h_start.value = first_hr
        self._update_gap_availability()
        self._sync_gap_widgets()
        self._clear_fit_statuses()
        self._update_fit_buttons()
        distance_text = (
            f" and {self.pace_data.total_km:.2f} km"
            if self.pace_data.total_km is not None
            else ""
        )
        if self.pace_data.gap_estimated:
            gap_text = (
                " Grade-adjusted pace estimated from the elevation profile."
            )
        elif self.pace_data.pace_grade_adjusted is not None:
            gap_text = " Grade-adjusted pace available."
        else:
            gap_text = ""
        prefix = (
            "Example interval session: "
            if source.startswith("example ")
            else ""
        )
        self._set_run_status(
            f"{prefix}Loaded {self.pace_data.size} points over "
            f"{self.pace_data.duration_min:.1f} min{distance_text}. "
            f"H_start set to {first_hr:.0f} bpm.{gap_text}"
        )
        self._update_pace_mode_note()
        self._update_drift_mode_note()
        self._update_slow_mode_note()
        self._draw_active()

    def _on_pace_data_cleared(self, *_args):
        self._clear_run_data()

    def _on_drift_data_cleared(self, *_args):
        self._clear_run_data()

    def _on_slow_data_cleared(self, *_args):
        self._clear_run_data()

    def _clear_run_data(self):
        self.pace_data = None
        self.use_gap.value = False
        self._update_gap_availability()
        self._sync_gap_widgets()
        self._clear_fit_statuses()
        self._update_fit_buttons()
        self._set_run_status("No run loaded.")
        self._update_pace_mode_note()
        self._update_drift_mode_note()
        self._update_slow_mode_note()
        self._draw_active()

    def _fit_pace_model(self, *_args):
        self._fit_run_model("pace")

    def _fit_drift_model(self, *_args):
        self._fit_run_model("drift")

    def _fit_slow_model(self, *_args):
        self._fit_run_model("slow")

    def _fit_run_model(self, model):
        data = self.pace_data
        if data is None or data.size < 3:
            return
        widgets = {
            "pace": self.pace_fit_status,
            "drift": self.drift_fit_status,
            "slow": self.slow_fit_status,
        }
        widget = widgets[model]
        try:
            result = fit_hr_model(
                data.time_min,
                data.pace_for(self.use_gap.value),
                data.hr,
                h_start=float(self.params.value("h_start")),
                h_rest=float(self.params.value("h_rest")),
                k_linear=float(self.params.value("k_linear")),
                tau=float(self.params.value("tau")),
                beta=float(self.params.value("beta")),
                b_slope=float(self.params.value("b_slope")),
                model=model,
                tau_d=float(self.params.value("tau_d")),
                v0=float(self.params.value("v0")),
                h_max=float(self.params.value("h_max")),
            )
        except Exception as exc:
            self._set_fit_status(widget, f"Fit failed: {exc}", error=True)
            return

        if not result.success:
            self._set_fit_status(
                widget, f"Fit failed: {result.message}", error=True
            )
            return

        with observable_batch():
            self.params.h_rest.value = round(result.h_rest, 1)
            self.params.k_linear.value = round(result.k_linear, 2)
            self.params.tau.value = round(result.tau, 2)
            if model == "drift":
                self.params.beta.value = round(result.beta, 2)
            if model == "slow":
                self.params.b_slope.value = round(result.b_slope, 3)

        # Recompute notes, the error line and the active plot.  This also
        # clears the fit labels, so set the successful one afterwards.
        self._on_parameter_change()
        text = (
            f"Fit: H_rest={result.h_rest:.1f} bpm, "
            f"k_linear={result.k_linear:.2f}, "
            f"tau={result.tau:.2f} min"
        )
        if model == "drift":
            text += f", beta={result.beta:.2f} bpm/min"
        elif model == "slow":
            text += (
                f", b_slope={result.b_slope:.3f} bpm/min per km/h "
                f"(tau_d={float(self.params.value('tau_d')):g} min, "
                f"v0={float(self.params.value('v0')):g} km/h fixed)"
            )
        text += f" · fit RMSE {result.rmse:.1f} bpm"
        metres = k_to_metres_per_excess_beat(result.k_linear)
        if np.isfinite(metres):
            text += f" · ≈{metres:.2f} m/excess beat"
        self._set_fit_status(widget, text)

    # ------------------------------------------------------------------
    # plots

    def draw_steady(self):
        """Steady-state heart rate as a function of pace."""
        pace = self.params.value("pace")
        h_rest = self.params.value("h_rest")
        k_linear = self.params.value("k_linear")
        k_sat = self.params.value("k_sat")
        h_max = self.params.value("h_max")
        if (
            None in (pace, h_rest, k_linear, k_sat, h_max)
            or pace <= 0
        ):
            # keep showing the last valid curve while the user is editing
            return

        pace = float(pace)
        h_rest_si = bpm_to_hz(float(h_rest))
        h_max_si = bpm_to_hz(float(h_max))
        k_lin_si = k_linear_to_si(float(k_linear))
        k_sat_si = k_sat_to_si(float(k_sat))

        pace_lo = max(0.5, 0.5 * pace)
        pace_hi = max(2.0 * pace, pace_lo + 0.1)
        if self.data is not None and self.data.size:
            data_lo, data_hi = self.data.pace_range()
            pace_lo = min(pace_lo, 0.95 * data_lo)
            pace_hi = max(pace_hi, 1.05 * data_hi)
        pace_lo = max(0.5, pace_lo)

        # The x-axis is linear in speed (km/h); pace labels are placed at
        # their reciprocal positions so the linear model is a straight line.
        speed_lo = 60.0 / pace_hi
        speed_hi = 60.0 / pace_lo
        pp = np.linspace(pace_lo, pace_hi, 300)
        xx = 60.0 / pp
        vv = pace_to_v(pp)
        H_lin = hz_to_bpm(h_inf_linear(vv, h_rest_si, k_lin_si))
        H_sat = hz_to_bpm(
            h_inf_saturating(vv, h_rest_si, h_max_si, k_sat_si)
        )
        hover = (
            "pace %{customdata:.2f} min/km (%{x:.1f} km/h)"
            "<br>H %{y:.0f} bpm<extra></extra>"
        )
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=xx,
                y=H_lin,
                mode="lines",
                name="linear",
                customdata=pp,
                hovertemplate=hover,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=xx,
                y=H_sat,
                mode="lines",
                name="saturating",
                customdata=pp,
                hovertemplate=hover,
            )
        )
        if self.data is not None and self.show_data.value:
            fig.add_trace(
                go.Scatter(
                    x=60.0 / self.data.pace,
                    y=self.data.hr,
                    mode="markers",
                    name="data",
                    marker={"size": 9, "symbol": "circle-open", "line": {"width": 2}},
                    customdata=self.data.pace,
                    hovertemplate=(
                        "data pace %{customdata:.2f} min/km"
                        " (%{x:.1f} km/h)"
                        "<br>HR %{y:.0f} bpm<extra></extra>"
                    ),
                )
            )
        fig.add_vline(
            x=60.0 / pace,
            line_dash="dot",
            line_color="gray",
            opacity=0.7,
        )

        speed_ticks = _nice_ticks(speed_lo, speed_hi)
        speed_ticks = np.unique(
            speed_ticks[(speed_ticks >= speed_lo) & (speed_ticks <= speed_hi)]
        )
        if speed_ticks.size == 0:
            speed_ticks = np.array([speed_lo, speed_hi])
        tickvals = speed_ticks
        ticktext = [_fmt_pace_short(60.0 / v) for v in tickvals]

        fig.update_layout(
            title="Steady-state heart rate vs pace",
            xaxis_title="pace (min/km)",
            yaxis_title="H (bpm)",
            xaxis={
                "range": [speed_lo, speed_hi],
                "tickvals": tickvals,
                "ticktext": ticktext,
            },
        )
        _add_speed_axis(
            fig,
            speed_lo,
            speed_hi,
            tickvals,
            [f"{v:g}" for v in tickvals],
        )
        self.plot_steady.draw(fig)

    def draw_free(self):
        """Exponential response with a free asymptote."""
        h_start = self.params.value("h_start")
        h_inf = self.params.value("h_inf")
        tau = self.params.value("tau")
        T_end = self.params.value("t_end")
        if (
            None in (h_start, h_inf, tau, T_end)
            or tau <= 0
            or T_end <= 0
        ):
            return

        h_start_si = bpm_to_hz(float(h_start))
        h_inf_si = bpm_to_hz(float(h_inf))
        tau_s = min_to_s(float(tau))
        T_end_min = float(T_end)
        t = np.linspace(0.0, min_to_s(T_end_min), 1000)
        H = exponential(t, h_start_si, h_inf_si, tau_s)
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(x=s_to_min(t), y=hz_to_bpm(H), mode="lines", name="H(t)")
        )
        fig.add_trace(
            go.Scatter(
                x=[0.0, T_end_min],
                y=[hz_to_bpm(h_inf_si)] * 2,
                mode="lines",
                name="H_inf",
                line={"dash": "dash"},
            )
        )
        fig.update_layout(
            title=(
                f"Free asymptote H_inf={hz_to_bpm(h_inf_si):.0f} bpm, "
                f"H_start={float(h_start):g} bpm, "
                f"tau={float(tau):g} min"
            ),
            xaxis_title="t (min)",
            yaxis_title="H (bpm)",
            xaxis={"range": [0.0, T_end_min]},
        )
        self.plot_free.draw(fig)

    def draw_pace(self):
        """Heart-rate response for a steady run, intervals, or real data."""
        if self.pace_mode.value == "intervals":
            self._draw_pace_intervals()
        elif self.pace_mode.value == "data":
            self._draw_pace_data()
        else:
            self._draw_pace_steady()

    def _draw_pace_steady(self):
        """Heart-rate response with H_inf determined by a constant pace."""
        pace = self.params.value("pace")
        h_start = self.params.value("h_start")
        h_rest = self.params.value("h_rest")
        k_linear = self.params.value("k_linear")
        h_max = self.params.value("h_max")
        tau = self.params.value("tau")
        T_end = self.params.value("t_end")
        if (
            None in (pace, h_start, h_rest, k_linear, h_max, tau, T_end)
            or pace <= 0
            or tau <= 0
            or T_end <= 0
        ):
            return

        pace = float(pace)
        h_start_si = bpm_to_hz(float(h_start))
        h_rest_si = bpm_to_hz(float(h_rest))
        h_max_si = bpm_to_hz(float(h_max))
        tau_s = min_to_s(float(tau))
        T_end_min = float(T_end)
        v = pace_to_v(pace)
        k_lin_si = k_linear_to_si(float(k_linear))

        H_inf_lin = h_inf_linear_capped(v, h_rest_si, k_lin_si, h_max_si)
        t = np.linspace(0.0, min_to_s(T_end_min), 1000)
        y_lin = np.minimum(
            exponential(t, h_start_si, H_inf_lin, tau_s), h_max_si
        )
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=s_to_min(t), y=hz_to_bpm(y_lin), mode="lines", name="model"
            )
        )
        fig.update_layout(
            title=(
                f"Pace-driven H_inf={hz_to_bpm(H_inf_lin):.0f} bpm, "
                f"pace={_fmt_pace(pace)}, H_start={float(h_start):g} bpm, "
                f"H_max={float(h_max):g} bpm, tau={float(tau):g} min"
            ),
            xaxis_title="t (min)",
            yaxis_title="H (bpm)",
            xaxis={"range": [0.0, T_end_min]},
        )
        _add_distance_axis(fig, v, T_end_min)
        self.plot_pace.draw(fig)

    def _draw_pace_intervals(self):
        """Heart-rate response for the fixed interval session."""
        h_start = self.params.value("h_start")
        h_rest = self.params.value("h_rest")
        k_linear = self.params.value("k_linear")
        h_max = self.params.value("h_max")
        tau = self.params.value("tau")
        if (
            None in (h_start, h_rest, k_linear, h_max, tau)
            or tau <= 0
        ):
            return

        h_start_si = bpm_to_hz(float(h_start))
        h_rest_si = bpm_to_hz(float(h_rest))
        h_max_si = bpm_to_hz(float(h_max))
        tau_s = min_to_s(float(tau))
        k_lin_si = k_linear_to_si(float(k_linear))

        segments = interval_segments()
        sim_segments = [
            (min_to_s(seg.duration_min), pace_to_v(seg.pace_min_per_km))
            for seg in segments
        ]
        t, y_lin = simulate_piecewise(
            sim_segments,
            h_start_si,
            tau_s,
            lambda v: h_inf_linear_capped(v, h_rest_si, k_lin_si, h_max_si),
        )
        y_lin = np.minimum(y_lin, h_max_si)

        times = [0.0]
        distances = [0.0]
        for seg in segments:
            times.append(times[-1] + seg.duration_min)
            distances.append(
                distances[-1] + seg.duration_min / seg.pace_min_per_km
            )
        total_min = times[-1]

        t_profile = [0.0]
        pace_profile = []
        for seg in segments:
            pace_profile.append(seg.pace_min_per_km)
            t_profile.append(t_profile[-1] + seg.duration_min)
        pace_profile.append(pace_profile[-1])
        pace_labels = [_fmt_pace(p) for p in pace_profile]

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=s_to_min(t), y=hz_to_bpm(y_lin), mode="lines", name="model"
            )
        )
        fig.add_trace(
            go.Scatter(
                x=t_profile,
                y=pace_profile,
                mode="lines",
                name="pace",
                line={"color": "#9aa4b2", "width": 2, "shape": "hv"},
                yaxis="y2",
                text=pace_labels,
                hovertemplate="%{text}<extra></extra>",
                opacity=0.85,
            )
        )

        t0 = 0.0
        for seg in segments:
            if seg.kind == "work":
                fig.add_vrect(
                    x0=t0,
                    x1=t0 + seg.duration_min,
                    fillcolor="rgba(220, 80, 60, 0.08)",
                    line_width=0,
                    layer="below",
                )
            t0 += seg.duration_min

        paces = [seg.pace_min_per_km for seg in segments]
        pace_lo = min(paces) - 0.2
        pace_hi = max(paces) + 0.2
        pace_ticks = _nice_ticks(pace_lo, pace_hi)
        pace_ticks = np.unique(
            pace_ticks[(pace_ticks >= pace_lo) & (pace_ticks <= pace_hi)]
        )
        if pace_ticks.size == 0:
            pace_ticks = np.array([min(paces), max(paces)])

        fig.update_layout(
            title=(
                f"Intervals: {WORK_REPS} × {WORK_MIN:g} min at "
                f"{_fmt_pace(WORK_PACE)} with {RECOVERY_MIN:g} min at "
                f"{_fmt_pace(RECOVERY_PACE)}"
            ),
            xaxis_title="t (min)",
            yaxis_title="H (bpm)",
            xaxis={"range": [0.0, total_min]},
            yaxis2={
                "overlaying": "y",
                "side": "right",
                "title": "pace (min/km)",
                "range": [pace_hi, pace_lo],
                "tickvals": pace_ticks,
                "ticktext": [_fmt_pace_short(p) for p in pace_ticks],
                "showgrid": False,
                "zeroline": False,
            },
        )
        _add_cumulative_distance_axis(fig, times, distances)
        self.plot_pace.draw(fig)

    @staticmethod
    def _downsample_run_data(data, use_gap=False, max_points=3000):
        pace = data.pace_for(use_gap)
        if data.size <= max_points:
            return data.time_min, pace, data.hr, data.distance_km
        idx = np.unique(
            np.linspace(0, data.size - 1, max_points).astype(int)
        )
        distance = (
            data.distance_km[idx] if data.distance_km is not None else None
        )
        return data.time_min[idx], pace[idx], data.hr[idx], distance

    def _draw_pace_data(self):
        """Compare the model with an uploaded real-world run."""
        h_start = self.params.value("h_start")
        h_rest = self.params.value("h_rest")
        k_linear = self.params.value("k_linear")
        h_max = self.params.value("h_max")
        tau = self.params.value("tau")
        if (
            None in (h_start, h_rest, k_linear, h_max, tau)
            or tau <= 0
        ):
            return

        h_start_si = bpm_to_hz(float(h_start))
        h_rest_si = bpm_to_hz(float(h_rest))
        h_max_si = bpm_to_hz(float(h_max))
        tau_s = min_to_s(float(tau))
        k_lin_si = k_linear_to_si(float(k_linear))

        data = self.pace_data
        if data is None or data.size < 2:
            self._set_error(self.pace_error, "")
            fig = go.Figure()
            fig.update_layout(
                title="Real-world run: no data loaded",
                xaxis_title="t (min)",
                yaxis_title="H (bpm)",
                annotations=[
                    {
                        "text": (
                            f"Upload a run file with {RUN_FORMATS} "
                            f"in the sidebar."
                        ),
                        "showarrow": False,
                        "xref": "paper",
                        "yref": "paper",
                        "x": 0.5,
                        "y": 0.5,
                    }
                ],
            )
            self.plot_pace.draw(fig)
            return

        times, paces, hr, distance_km = self._downsample_run_data(
            data, self.use_gap.value
        )
        segments = []
        for i in range(len(times) - 1):
            dt_min = times[i + 1] - times[i]
            if dt_min <= 0:
                continue
            avg_pace = 0.5 * (paces[i] + paces[i + 1])
            segments.append((min_to_s(dt_min), pace_to_v(avg_pace)))
        if not segments:
            return

        t_model, y_model = simulate_piecewise(
            segments,
            h_start_si,
            tau_s,
            lambda v: h_inf_linear_capped(v, h_rest_si, k_lin_si, h_max_si),
        )
        y_model = np.minimum(y_model, h_max_si)
        model_at_data = np.interp(
            times, s_to_min(t_model), hz_to_bpm(y_model)
        )
        rmse, mae, bias = hr_error_metrics(model_at_data, hr)
        self._set_error(
            self.pace_error,
            f"Model–actual HR: RMSE {rmse:.1f} bpm · MAE {mae:.1f} bpm · "
            f"bias {bias:+.1f} bpm",
        )

        if distance_km is not None and distance_km.size == times.size:
            distances = distance_km - distance_km[0]
        else:
            distances = np.concatenate(
                [
                    [0.0],
                    np.cumsum(
                        np.diff(times) / (0.5 * (paces[:-1] + paces[1:]))
                    ),
                ]
            )

        pace_lo = max(0.5, float(np.min(paces)) - 0.2)
        pace_hi = float(np.max(paces)) + 0.2
        pace_ticks = _nice_ticks(pace_lo, pace_hi)
        pace_ticks = np.unique(
            pace_ticks[(pace_ticks >= pace_lo) & (pace_ticks <= pace_hi)]
        )
        if pace_ticks.size == 0:
            pace_ticks = np.array([min(paces), max(paces)])

        pace_trace_name = self._pace_trace_name(data)
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=s_to_min(t_model),
                y=hz_to_bpm(y_model),
                mode="lines",
                name="model",
                line={"color": "#1f77b4"},
            )
        )
        fig.add_trace(
            go.Scatter(
                x=times,
                y=hr,
                mode="lines+markers" if data.size <= 300 else "lines",
                name="actual HR",
                line={"color": "#d62728"},
                marker={"size": 3},
            )
        )
        fig.add_trace(
            go.Scatter(
                x=times,
                y=paces,
                mode="lines",
                name=pace_trace_name,
                line={"color": "#9aa4b2", "width": 2},
                yaxis="y2",
                text=[_fmt_pace(p) for p in paces],
                hovertemplate="%{text}<extra></extra>",
                opacity=0.85,
            )
        )
        fig.update_layout(
            title="Real-world run: model vs actual HR",
            xaxis_title="t (min)",
            yaxis_title="H (bpm)",
            xaxis={"range": [0.0, float(times[-1])]},
            yaxis2={
                "overlaying": "y",
                "side": "right",
                "title": "pace (min/km)",
                "range": [pace_hi, pace_lo],
                "tickvals": pace_ticks,
                "ticktext": [_fmt_pace_short(p) for p in pace_ticks],
                "showgrid": False,
                "zeroline": False,
            },
        )
        _add_cumulative_distance_axis(fig, times, distances)
        self.plot_pace.draw(fig)

    def draw_drift(self):
        """Cardiac drift plot for a steady run, intervals, or real data."""
        if self.drift_mode.value == "data":
            self._draw_drift_data()
        elif self.drift_mode.value == "intervals":
            self._draw_drift_intervals()
        else:
            self._draw_drift_steady()

    def _draw_drift_steady(self):
        """Heart-rate response with a linearly drifting asymptote."""
        pace = self.params.value("pace")
        h_start = self.params.value("h_start")
        h_rest = self.params.value("h_rest")
        k_linear = self.params.value("k_linear")
        h_max = self.params.value("h_max")
        beta = self.params.value("beta")
        tau = self.params.value("tau")
        T_end = self.params.value("t_end")
        if (
            None in (
                pace,
                h_start,
                h_rest,
                k_linear,
                h_max,
                beta,
                tau,
                T_end,
            )
            or pace <= 0
            or tau <= 0
            or T_end <= 0
        ):
            return

        pace = float(pace)
        h_start_si = bpm_to_hz(float(h_start))
        h_rest_si = bpm_to_hz(float(h_rest))
        h_max_si = bpm_to_hz(float(h_max))
        beta_si = beta_to_si(float(beta))
        tau_s = min_to_s(float(tau))
        T_end_min = float(T_end)
        v = pace_to_v(pace)
        H_inf_base = h_inf_linear_capped(
            v, h_rest_si, k_linear_to_si(float(k_linear)), h_max_si
        )

        t = np.linspace(0.0, min_to_s(T_end_min), 1000)
        H = np.minimum(
            drift_response(t, h_start_si, H_inf_base, beta_si, tau_s),
            h_max_si,
        )
        asymptote = np.minimum(
            drift_asymptote(t, H_inf_base, beta_si), h_max_si
        )
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(x=s_to_min(t), y=hz_to_bpm(H), mode="lines", name="H(t)")
        )
        fig.add_trace(
            go.Scatter(
                x=s_to_min(t),
                y=hz_to_bpm(asymptote),
                mode="lines",
                name="H_inf_drift(t)",
                line={"dash": "dash"},
            )
        )
        fig.update_layout(
            title=(
                f"Cardiac drift H_inf={hz_to_bpm(H_inf_base):.0f} bpm, "
                f"beta={float(beta):g} bpm/min, pace={_fmt_pace(pace)}, "
                f"H_start={float(h_start):g} bpm, tau={float(tau):g} min"
            ),
            xaxis_title="t (min)",
            yaxis_title="H (bpm)",
            xaxis={"range": [0.0, T_end_min]},
        )
        _add_distance_axis(fig, v, T_end_min)
        self.plot_drift.draw(fig)

    def _draw_drift_intervals(self):
        """Cardiac drift applied to the fixed interval session."""
        h_start = self.params.value("h_start")
        h_rest = self.params.value("h_rest")
        k_linear = self.params.value("k_linear")
        h_max = self.params.value("h_max")
        beta = self.params.value("beta")
        tau = self.params.value("tau")
        if (
            None in (h_start, h_rest, k_linear, h_max, beta, tau)
            or tau <= 0
        ):
            return

        h_start_si = bpm_to_hz(float(h_start))
        h_rest_si = bpm_to_hz(float(h_rest))
        h_max_si = bpm_to_hz(float(h_max))
        k_lin_si = k_linear_to_si(float(k_linear))
        beta_si = beta_to_si(float(beta))
        tau_s = min_to_s(float(tau))

        segments = interval_segments()
        sim_segments = [
            (min_to_s(seg.duration_min), pace_to_v(seg.pace_min_per_km))
            for seg in segments
        ]
        t, y = simulate_piecewise(
            sim_segments,
            h_start_si,
            tau_s,
            lambda v: h_inf_linear_capped(v, h_rest_si, k_lin_si, h_max_si),
            beta=beta_si,
        )
        y = np.minimum(y, h_max_si)

        times = [0.0]
        distances = [0.0]
        for seg in segments:
            times.append(times[-1] + seg.duration_min)
            distances.append(
                distances[-1] + seg.duration_min / seg.pace_min_per_km
            )
        total_min = times[-1]

        t_profile = [0.0]
        pace_profile = []
        for seg in segments:
            pace_profile.append(seg.pace_min_per_km)
            t_profile.append(t_profile[-1] + seg.duration_min)
        pace_profile.append(pace_profile[-1])
        pace_labels = [_fmt_pace(p) for p in pace_profile]

        asym_x = []
        asym_y = []
        t0 = 0.0
        for seg in segments:
            h_inf = h_inf_linear_capped(
                pace_to_v(seg.pace_min_per_km),
                h_rest_si,
                k_lin_si,
                h_max_si,
            )
            t1 = t0 + seg.duration_min
            asym_x.extend([t0, t1, None])
            asym_y.extend(
                [
                    hz_to_bpm(
                        min(h_max_si, h_inf + beta_si * min_to_s(t0))
                    ),
                    hz_to_bpm(
                        min(h_max_si, h_inf + beta_si * min_to_s(t1))
                    ),
                    None,
                ]
            )
            t0 = t1

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=s_to_min(t), y=hz_to_bpm(y), mode="lines", name="drift model"
            )
        )
        fig.add_trace(
            go.Scatter(
                x=asym_x,
                y=asym_y,
                mode="lines",
                name="drift asymptote",
                line={"color": "#ff7f0e", "dash": "dash"},
                opacity=0.8,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=t_profile,
                y=pace_profile,
                mode="lines",
                name="pace",
                line={"color": "#9aa4b2", "width": 2, "shape": "hv"},
                yaxis="y2",
                text=pace_labels,
                hovertemplate="%{text}<extra></extra>",
                opacity=0.85,
            )
        )

        t0 = 0.0
        for seg in segments:
            if seg.kind == "work":
                fig.add_vrect(
                    x0=t0,
                    x1=t0 + seg.duration_min,
                    fillcolor="rgba(220, 80, 60, 0.08)",
                    line_width=0,
                    layer="below",
                )
            t0 += seg.duration_min

        paces = [seg.pace_min_per_km for seg in segments]
        pace_lo = min(paces) - 0.2
        pace_hi = max(paces) + 0.2
        pace_ticks = _nice_ticks(pace_lo, pace_hi)
        pace_ticks = np.unique(
            pace_ticks[(pace_ticks >= pace_lo) & (pace_ticks <= pace_hi)]
        )
        if pace_ticks.size == 0:
            pace_ticks = np.array([min(paces), max(paces)])

        fig.update_layout(
            title=(
                f"Intervals with cardiac drift: {WORK_REPS} × "
                f"{WORK_MIN:g} min at {_fmt_pace(WORK_PACE)}, "
                f"beta={float(beta):g} bpm/min"
            ),
            xaxis_title="t (min)",
            yaxis_title="H (bpm)",
            xaxis={"range": [0.0, total_min]},
            yaxis2={
                "overlaying": "y",
                "side": "right",
                "title": "pace (min/km)",
                "range": [pace_hi, pace_lo],
                "tickvals": pace_ticks,
                "ticktext": [_fmt_pace_short(p) for p in pace_ticks],
                "showgrid": False,
                "zeroline": False,
            },
        )
        _add_cumulative_distance_axis(fig, times, distances)
        self.plot_drift.draw(fig)

    def _draw_drift_data(self):
        """Compare the drift model with an uploaded real-world run."""
        h_start = self.params.value("h_start")
        h_rest = self.params.value("h_rest")
        k_linear = self.params.value("k_linear")
        h_max = self.params.value("h_max")
        beta = self.params.value("beta")
        tau = self.params.value("tau")
        if (
            None in (h_start, h_rest, k_linear, h_max, beta, tau)
            or tau <= 0
        ):
            return

        h_start_si = bpm_to_hz(float(h_start))
        h_rest_si = bpm_to_hz(float(h_rest))
        h_max_si = bpm_to_hz(float(h_max))
        k_lin_si = k_linear_to_si(float(k_linear))
        beta_si = beta_to_si(float(beta))
        tau_s = min_to_s(float(tau))

        data = self.pace_data
        if data is None or data.size < 2:
            self._set_error(self.drift_error, "")
            fig = go.Figure()
            fig.update_layout(
                title="Cardiac drift: no data loaded",
                xaxis_title="t (min)",
                yaxis_title="H (bpm)",
                annotations=[
                    {
                        "text": (
                            f"Upload a run file with {RUN_FORMATS} "
                            f"in the sidebar."
                        ),
                        "showarrow": False,
                        "xref": "paper",
                        "yref": "paper",
                        "x": 0.5,
                        "y": 0.5,
                    }
                ],
            )
            self.plot_drift.draw(fig)
            return

        times, paces, hr, distance_km = self._downsample_run_data(
            data, self.use_gap.value
        )
        segments = []
        for i in range(len(times) - 1):
            dt_min = times[i + 1] - times[i]
            if dt_min <= 0:
                continue
            avg_pace = 0.5 * (paces[i] + paces[i + 1])
            segments.append((min_to_s(dt_min), pace_to_v(avg_pace)))
        if not segments:
            return

        t_model, y_model = simulate_piecewise(
            segments,
            h_start_si,
            tau_s,
            lambda v: h_inf_linear_capped(
                v, h_rest_si, k_lin_si, h_max_si
            ),
            beta=beta_si,
        )
        y_model = np.minimum(y_model, h_max_si)
        model_at_data = np.interp(
            times, s_to_min(t_model), hz_to_bpm(y_model)
        )
        rmse, mae, bias = hr_error_metrics(model_at_data, hr)
        self._set_error(
            self.drift_error,
            f"Model–actual HR: RMSE {rmse:.1f} bpm · MAE {mae:.1f} bpm · "
            f"bias {bias:+.1f} bpm",
        )

        if distance_km is not None and distance_km.size == times.size:
            distances = distance_km - distance_km[0]
        else:
            distances = np.concatenate(
                [
                    [0.0],
                    np.cumsum(
                        np.diff(times) / (0.5 * (paces[:-1] + paces[1:]))
                    ),
                ]
            )

        h_inf_series = np.minimum(
            h_max_si,
            h_rest_si
            + k_lin_si * pace_to_v(paces)
            + beta_si * min_to_s(times),
        )
        h_inf_series = hz_to_bpm(h_inf_series)

        pace_lo = max(0.5, float(np.min(paces)) - 0.2)
        pace_hi = float(np.max(paces)) + 0.2
        pace_ticks = _nice_ticks(pace_lo, pace_hi)
        pace_ticks = np.unique(
            pace_ticks[(pace_ticks >= pace_lo) & (pace_ticks <= pace_hi)]
        )
        if pace_ticks.size == 0:
            pace_ticks = np.array([min(paces), max(paces)])

        pace_trace_name = self._pace_trace_name(data)
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=s_to_min(t_model),
                y=hz_to_bpm(y_model),
                mode="lines",
                name="drift model",
                line={"color": "#1f77b4"},
            )
        )
        fig.add_trace(
            go.Scatter(
                x=times,
                y=hr,
                mode="lines+markers" if data.size <= 300 else "lines",
                name="actual HR",
                line={"color": "#d62728"},
                marker={"size": 3},
            )
        )
        fig.add_trace(
            go.Scatter(
                x=times,
                y=h_inf_series,
                mode="lines",
                name="drift asymptote",
                line={"color": "#ff7f0e", "dash": "dash"},
                opacity=0.8,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=times,
                y=paces,
                mode="lines",
                name=pace_trace_name,
                line={"color": "#9aa4b2", "width": 2},
                yaxis="y2",
                text=[_fmt_pace(p) for p in paces],
                hovertemplate="%{text}<extra></extra>",
                opacity=0.85,
            )
        )
        fig.update_layout(
            title="Cardiac drift: model vs actual HR",
            xaxis_title="t (min)",
            yaxis_title="H (bpm)",
            xaxis={"range": [0.0, float(times[-1])]},
            yaxis2={
                "overlaying": "y",
                "side": "right",
                "title": "pace (min/km)",
                "range": [pace_hi, pace_lo],
                "tickvals": pace_ticks,
                "ticktext": [_fmt_pace_short(p) for p in pace_ticks],
                "showgrid": False,
                "zeroline": False,
            },
        )
        _add_cumulative_distance_axis(fig, times, distances)
        self.plot_drift.draw(fig)

    # ------------------------------------------------------------------
    # slow component

    def draw_slow(self):
        """Slow-component plot for a steady run, intervals, or real data."""
        if self.slow_mode.value == "data":
            self._draw_slow_data()
        elif self.slow_mode.value == "intervals":
            self._draw_slow_intervals()
        else:
            self._draw_slow_steady()

    def _slow_settings(self):
        return {
            "h_start": self.params.value("h_start"),
            "h_rest": self.params.value("h_rest"),
            "k_linear": self.params.value("k_linear"),
            "h_max": self.params.value("h_max"),
            "tau": self.params.value("tau"),
            "tau_d": self.params.value("tau_d"),
            "b_slope": self.params.value("b_slope"),
            "v0": self.params.value("v0"),
        }

    @staticmethod
    def _slow_si(settings):
        return {
            "h_start": bpm_to_hz(float(settings["h_start"])),
            "h_rest": bpm_to_hz(float(settings["h_rest"])),
            "k_linear": k_linear_to_si(float(settings["k_linear"])),
            "h_max": bpm_to_hz(float(settings["h_max"])),
            "tau": min_to_s(float(settings["tau"])),
            "tau_d": min_to_s(float(settings["tau_d"])),
            "b_slope": float(settings["b_slope"]),
            "v0": float(settings["v0"]),
        }

    @staticmethod
    def _slow_functions(si):
        h_inf = lambda v: h_inf_linear_capped(
            v, si["h_rest"], si["k_linear"], si["h_max"]
        )

        def drift(v):
            base = drift_rate_bpm(v, si["b_slope"], si["v0"])
            reserve = drift_reserve_factor(
                v, si["h_rest"], si["k_linear"], si["h_max"]
            )
            return beta_to_si(base * reserve)

        return h_inf, drift

    @staticmethod
    def _asymptote_bpm(si, drift, velocities):
        """Pace asymptote in bpm; ``drift`` must be in Hz."""
        return hz_to_bpm(
            si["h_rest"] + si["k_linear"] * np.asarray(velocities)
        ) + hz_to_bpm(drift)

    def _draw_slow_steady(self):
        """Constant-pace response with a saturating drift state."""
        settings = self._slow_settings()
        pace = self.params.value("pace")
        T_end = self.params.value("t_end")
        if (
            None in settings.values()
            or pace is None
            or pace <= 0
            or settings["tau"] <= 0
            or settings["tau_d"] <= 0
            or T_end is None
            or T_end <= 0
        ):
            return

        si = self._slow_si(settings)
        h_inf, drift = self._slow_functions(si)
        pace = float(pace)
        v = pace_to_v(pace)
        t, h, d = simulate_slow(
            [(min_to_s(float(T_end)), v)],
            si["h_start"],
            si["tau"],
            si["tau_d"],
            h_inf,
            drift,
        )
        velocities = np.full(t.size, v)
        h = np.minimum(h, si["h_max"])
        asymptote = np.minimum(
            self._asymptote_bpm(si, d, velocities),
            hz_to_bpm(si["h_max"]),
        )

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(x=s_to_min(t), y=hz_to_bpm(h), mode="lines", name="H(t)")
        )
        fig.add_trace(
            go.Scatter(
                x=s_to_min(t),
                y=asymptote,
                mode="lines",
                name="H_inf(t)",
                line={"dash": "dash"},
            )
        )
        fig.add_trace(
            go.Scatter(
                x=s_to_min(t),
                y=hz_to_bpm(d),
                mode="lines",
                name="drift D(t)",
                line={"dash": "dot", "width": 1},
                opacity=0.7,
            )
        )
        fig.update_layout(
            title=(
                f"Slow component: b={settings['b_slope']:g} bpm/min per km/h, "
                f"v0={settings['v0']:g} km/h, "
                f"tau_d={settings['tau_d']:g} min, pace={_fmt_pace(pace)}"
            ),
            xaxis_title="t (min)",
            yaxis_title="H (bpm)",
            xaxis={"range": [0.0, float(T_end)]},
        )
        _add_distance_axis(fig, v, float(T_end))
        self.plot_slow.draw(fig)

    def _draw_slow_intervals(self):
        """Slow drift applied to the fixed interval session."""
        settings = self._slow_settings()
        if (
            None in settings.values()
            or settings["tau"] <= 0
            or settings["tau_d"] <= 0
        ):
            return

        si = self._slow_si(settings)
        h_inf, drift = self._slow_functions(si)
        segments = interval_segments()
        sim_segments = [
            (min_to_s(seg.duration_min), pace_to_v(seg.pace_min_per_km))
            for seg in segments
        ]
        t, h, d = simulate_slow(
            sim_segments,
            si["h_start"],
            si["tau"],
            si["tau_d"],
            h_inf,
            drift,
        )

        boundaries = np.concatenate(
            ([0.0], np.cumsum([seg.duration_min for seg in segments]))
        )
        paces = np.array([seg.pace_min_per_km for seg in segments])
        index = np.clip(
            np.searchsorted(boundaries[1:], s_to_min(t), side="right"),
            0,
            paces.size - 1,
        )
        v_t = pace_to_v(paces[index])
        h = np.minimum(h, si["h_max"])
        asymptote = np.minimum(
            self._asymptote_bpm(si, d, v_t), hz_to_bpm(si["h_max"])
        )

        t_profile = [0.0]
        pace_profile = []
        for seg in segments:
            pace_profile.append(seg.pace_min_per_km)
            t_profile.append(t_profile[-1] + seg.duration_min)
        pace_profile.append(pace_profile[-1])
        pace_labels = [_fmt_pace(p) for p in pace_profile]

        times = boundaries
        distances = [0.0]
        for seg in segments:
            distances.append(
                distances[-1] + seg.duration_min / seg.pace_min_per_km
            )

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=s_to_min(t), y=hz_to_bpm(h), mode="lines", name="H(t)"
            )
        )
        fig.add_trace(
            go.Scatter(
                x=s_to_min(t),
                y=asymptote,
                mode="lines",
                name="H_inf(t)",
                line={"color": "#ff7f0e", "dash": "dash"},
                opacity=0.8,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=t_profile,
                y=pace_profile,
                mode="lines",
                name="pace",
                line={"color": "#9aa4b2", "width": 2, "shape": "hv"},
                yaxis="y2",
                text=pace_labels,
                hovertemplate="%{text}<extra></extra>",
                opacity=0.85,
            )
        )

        t0 = 0.0
        for seg in segments:
            if seg.kind == "work":
                fig.add_vrect(
                    x0=t0,
                    x1=t0 + seg.duration_min,
                    fillcolor="rgba(220, 80, 60, 0.08)",
                    line_width=0,
                    layer="below",
                )
            t0 += seg.duration_min

        pace_lo = float(np.min(paces)) - 0.2
        pace_hi = float(np.max(paces)) + 0.2
        pace_ticks = _nice_ticks(pace_lo, pace_hi)
        pace_ticks = np.unique(
            pace_ticks[(pace_ticks >= pace_lo) & (pace_ticks <= pace_hi)]
        )
        if pace_ticks.size == 0:
            pace_ticks = np.array([pace_lo, pace_hi])

        fig.update_layout(
            title=(
                f"Intervals with slow drift: {WORK_REPS} × "
                f"{WORK_MIN:g} min at {_fmt_pace(WORK_PACE)}, "
                f"b={settings['b_slope']:g} bpm/min per km/h"
            ),
            xaxis_title="t (min)",
            yaxis_title="H (bpm)",
            xaxis={"range": [0.0, float(boundaries[-1])]},
            yaxis2={
                "overlaying": "y",
                "side": "right",
                "title": "pace (min/km)",
                "range": [pace_hi, pace_lo],
                "tickvals": pace_ticks,
                "ticktext": [_fmt_pace_short(p) for p in pace_ticks],
                "showgrid": False,
                "zeroline": False,
            },
        )
        _add_cumulative_distance_axis(fig, times, distances)
        self.plot_slow.draw(fig)

    def _draw_slow_data(self):
        """Compare the slow-component model with an uploaded run."""
        settings = self._slow_settings()
        if (
            None in settings.values()
            or settings["tau"] <= 0
            or settings["tau_d"] <= 0
        ):
            return

        si = self._slow_si(settings)
        h_inf, drift = self._slow_functions(si)

        data = self.pace_data
        if data is None or data.size < 2:
            self._set_error(self.slow_error, "")
            fig = go.Figure()
            fig.update_layout(
                title="Slow component: no data loaded",
                xaxis_title="t (min)",
                yaxis_title="H (bpm)",
                annotations=[
                    {
                        "text": (
                            f"Upload a run file with {RUN_FORMATS} "
                            f"in the sidebar."
                        ),
                        "showarrow": False,
                        "xref": "paper",
                        "yref": "paper",
                        "x": 0.5,
                        "y": 0.5,
                    }
                ],
            )
            self.plot_slow.draw(fig)
            return

        times, paces, hr, distance_km = self._downsample_run_data(
            data, self.use_gap.value
        )
        segments = []
        for i in range(len(times) - 1):
            dt_min = times[i + 1] - times[i]
            if dt_min <= 0:
                continue
            avg_pace = 0.5 * (paces[i] + paces[i + 1])
            segments.append((min_to_s(dt_min), pace_to_v(avg_pace)))
        if not segments:
            return

        t_model, y_model, d_model = simulate_slow(
            segments,
            si["h_start"],
            si["tau"],
            si["tau_d"],
            h_inf,
            drift,
        )
        y_model = np.minimum(y_model, si["h_max"])
        model_at_data = np.interp(
            times, s_to_min(t_model), hz_to_bpm(y_model)
        )
        rmse, mae, bias = hr_error_metrics(model_at_data, hr)
        self._set_error(
            self.slow_error,
            f"Model–actual HR: RMSE {rmse:.1f} bpm · MAE {mae:.1f} bpm · "
            f"bias {bias:+.1f} bpm",
        )

        if distance_km is not None and distance_km.size == times.size:
            distances = distance_km - distance_km[0]
        else:
            distances = np.concatenate(
                [
                    [0.0],
                    np.cumsum(
                        np.diff(times) / (0.5 * (paces[:-1] + paces[1:]))
                    ),
                ]
            )

        # D is in Hz, like the plots in the other slow modes.
        drift_at_data = np.interp(times, s_to_min(t_model), d_model)
        asymptote = np.minimum(
            self._asymptote_bpm(si, drift_at_data, pace_to_v(paces)),
            hz_to_bpm(si["h_max"]),
        )

        pace_lo = max(0.5, float(np.min(paces)) - 0.2)
        pace_hi = float(np.max(paces)) + 0.2
        pace_ticks = _nice_ticks(pace_lo, pace_hi)
        pace_ticks = np.unique(
            pace_ticks[(pace_ticks >= pace_lo) & (pace_ticks <= pace_hi)]
        )
        if pace_ticks.size == 0:
            pace_ticks = np.array([min(paces), max(paces)])

        pace_trace_name = self._pace_trace_name(data)
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=s_to_min(t_model),
                y=hz_to_bpm(y_model),
                mode="lines",
                name="slow model",
                line={"color": "#1f77b4"},
            )
        )
        fig.add_trace(
            go.Scatter(
                x=times,
                y=hr,
                mode="lines+markers" if data.size <= 300 else "lines",
                name="actual HR",
                line={"color": "#d62728"},
                marker={"size": 3},
            )
        )
        fig.add_trace(
            go.Scatter(
                x=times,
                y=asymptote,
                mode="lines",
                name="drifting asymptote",
                line={"color": "#ff7f0e", "dash": "dash"},
                opacity=0.8,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=times,
                y=paces,
                mode="lines",
                name=pace_trace_name,
                line={"color": "#9aa4b2", "width": 2},
                yaxis="y2",
                text=[_fmt_pace(p) for p in paces],
                hovertemplate="%{text}<extra></extra>",
                opacity=0.85,
            )
        )
        fig.update_layout(
            title="Slow component: model vs actual HR",
            xaxis_title="t (min)",
            yaxis_title="H (bpm)",
            xaxis={"range": [0.0, float(times[-1])]},
            yaxis2={
                "overlaying": "y",
                "side": "right",
                "title": "pace (min/km)",
                "range": [pace_hi, pace_lo],
                "tickvals": pace_ticks,
                "ticktext": [_fmt_pace_short(p) for p in pace_ticks],
                "showgrid": False,
                "zeroline": False,
            },
        )
        _add_cumulative_distance_axis(fig, times, distances)
        self.plot_slow.draw(fig)
