import plotly.graph_objects as go

from the_running_model.app import (
    _add_cumulative_distance_axis,
    _add_distance_axis,
    _add_speed_axis,
    _fmt_pace,
    _fmt_pace_short,
)


def test_pace_formatting():
    assert _fmt_pace(4.0) == "4:00/km"
    assert _fmt_pace(4.5) == "4:30/km"
    assert _fmt_pace(4.999) == "5:00/km"
    assert _fmt_pace_short(4.5) == "4:30"


def test_secondary_axes_are_rendered_by_plotly():
    # Plotly only shows a secondary axis if a trace references it.
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1]))
    _add_speed_axis(
        fig, 7.5, 30.0, [7.5, 15.0, 30.0], ["7.5", "15.0", "30.0"]
    )
    assert fig.layout.xaxis2.overlaying == "x"
    assert fig.layout.xaxis2.side == "top"
    assert fig.layout.xaxis2.range == (7.5, 30.0)
    assert fig.layout.xaxis2.ticktext == ("7.5", "15.0", "30.0")
    assert any(trace.xaxis == "x2" for trace in fig.data)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1]))
    _add_distance_axis(fig, 4.0, 60.0)
    assert fig.layout.xaxis2.title.text == "distance (km)"
    assert any(trace.xaxis == "x2" for trace in fig.data)


def test_cumulative_distance_axis_uses_piecewise_times():
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1]))
    _add_cumulative_distance_axis(fig, [0.0, 10.0, 20.0], [0.0, 2.0, 4.0])
    assert fig.layout.xaxis2.title.text == "distance (km)"
    assert fig.layout.xaxis2.range == (0.0, 20.0)
    # The distance tick at 2 km is reached after 10 min.
    assert 10.0 in tuple(fig.layout.xaxis2.tickvals)

    fig = go.Figure()
    _add_cumulative_distance_axis(fig, [0.0, 10.0], [0.0, 3.5])
    assert all(float(text) <= 3.5 for text in fig.layout.xaxis2.ticktext)


def test_slow_data_asymptote_stays_in_bpm():
    # Regression: the drift state must not be converted from bpm to bpm
    # twice, which made the dashed asymptote 60x too high.
    import numpy as np
    from types import MethodType, SimpleNamespace

    from the_running_model.app import TheRunningModel
    from the_running_model.data import RunData
    from the_running_model.parameters import Parameters

    times = np.linspace(0.0, 40.0, 401)
    data = RunData(
        time_min=times,
        pace=np.full_like(times, 4.5),
        hr=np.full_like(times, 150.0),
    )

    class Plot:
        fig = None

        def draw(self, fig):
            self.fig = fig

    class Widget:
        ui_children = []
        ui_style = ""

    fake = SimpleNamespace(
        params=Parameters(),
        pace_data=data,
        use_gap=SimpleNamespace(value=False),
        plot_slow=Plot(),
        slow_error=Widget(),
        _pace_trace_name=lambda _data: "data pace",
        _downsample_run_data=TheRunningModel._downsample_run_data,
        _slow_si=TheRunningModel._slow_si,
        _slow_functions=TheRunningModel._slow_functions,
        _asymptote_bpm=TheRunningModel._asymptote_bpm,
        _set_error=lambda _widget, _text: None,
    )
    fake._slow_settings = MethodType(
        TheRunningModel._slow_settings, fake
    )
    TheRunningModel._draw_slow_data(fake)

    traces = {trace.name: trace for trace in fake.plot_slow.fig.data}
    asymptote = np.asarray(traces["drifting asymptote"].y)
    model = np.asarray(traces["slow model"].y)
    assert asymptote.max() < 250.0
    assert model.max() < 250.0
    assert asymptote.min() > 100.0


def test_data_mode_drawers_render_the_bundled_example():
    from types import MethodType, SimpleNamespace

    import numpy as np

    from the_running_model.app import TheRunningModel, _example_run_csv
    from the_running_model.data import parse_run_csv
    from the_running_model.parameters import Parameters

    data = parse_run_csv(_example_run_csv().encode("utf-8"))
    cases = (
        ("_draw_pace_data", "plot_pace", "pace_error", "model"),
        ("_draw_drift_data", "plot_drift", "drift_error", "drift model"),
        ("_draw_slow_data", "plot_slow", "slow_error", "slow model"),
    )

    class Plot:
        fig = None

        def draw(self, fig):
            self.fig = fig

    class Widget:
        ui_children = []
        ui_style = ""

    for method_name, plot_attr, error_attr, trace_name in cases:
        fake = SimpleNamespace(
            params=Parameters(),
            pace_data=data,
            use_gap=SimpleNamespace(value=False),
            _pace_trace_name=lambda _data: "data pace",
            _downsample_run_data=TheRunningModel._downsample_run_data,
            _set_error=lambda _widget, _text: None,
        )
        setattr(fake, plot_attr, Plot())
        setattr(fake, error_attr, Widget())
        if trace_name == "slow model":
            fake._slow_settings = MethodType(
                TheRunningModel._slow_settings, fake
            )
            fake._slow_si = TheRunningModel._slow_si
            fake._slow_functions = TheRunningModel._slow_functions
            fake._asymptote_bpm = TheRunningModel._asymptote_bpm

        getattr(TheRunningModel, method_name)(fake)

        fig = getattr(fake, plot_attr).fig
        traces = {trace.name: trace for trace in fig.data}
        model = np.asarray(traces[trace_name].y, dtype=float)
        assert np.all(np.isfinite(model))
        assert model.max() <= 190.0 + 1e-6
