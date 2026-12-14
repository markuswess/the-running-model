"""Least-squares fitting of the heart-rate model to real runs.

The fit is deliberately implemented with NumPy only so it also works in the
browser/Pyodide build.  For fixed time constants the ODE is linear in the
remaining amplitudes, so the code solves that linear least-squares problem and
searches over the fast time constant ``tau``.  Any parameter may be held fixed
beforehand, in which case only the remaining ones are solved for.

Three model variants share the machinery:

``pace``
    ``H_inf = H_rest + k_linear * v``
``drift``
    ``H_inf = H_rest + k_linear * v + beta * t``
``slow``
    a pace-gated slow drift state on top of the linear pace relation.

:func:`fit_hr_model` fits a single run; :func:`fit_hr_model_pooled` fits one
shared parameter set to several runs at once (each run keeps its own
``H_start``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .models import drift_rate_bpm, simulate_piecewise, simulate_slow
from .units import (
    beta_to_si,
    bpm_to_hz,
    hz_to_bpm,
    k_linear_to_si,
    min_to_s,
    pace_to_v,
    s_to_min,
)

#: Allowed range for the parameters that can be fitted or fixed.
PARAM_BOUNDS = {
    "h_rest": (20.0, 120.0),
    "k_linear": (0.0, 30.0),
    "tau": (0.05, 20.0),
    "beta": (0.0, 5.0),
    "b_slope": (0.0, 5.0),
}
TAU_RANGE = PARAM_BOUNDS["tau"]
TAU_D_RANGE = (1.0, 240.0)
V0_RANGE = (0.0, 20.0)

#: Parameters that enter the model linearly for fixed time constants.
LINEAR_PARAMS = ("h_rest", "k_linear", "beta")

MODELS = ("pace", "drift", "slow")

_ZERO_INF = lambda _v: 0.0
_TAU_GRID = np.geomspace(*TAU_RANGE, 50)
_TAU_REFINE = 40


@dataclass(frozen=True)
class FitResult:
    h_rest: float
    k_linear: float
    tau: float
    beta: float
    rmse: float
    mae: float
    bias: float
    success: bool
    message: str
    nfev: int
    fixed: tuple[str, ...] = ()
    b_slope: float = 0.0
    model: str = "pace"


def fit_hr_model(
    times_min,
    paces_min_per_km,
    hr_bpm,
    *,
    h_start,
    h_rest,
    k_linear,
    tau,
    beta=0.0,
    b_slope=0.1,
    model="pace",
    tau_d=30.0,
    v0=10.0,
    h_max=190.0,
    max_hr_fraction=0.92,
    fixed=None,
    max_points=800,
):
    """Fit ``H_rest``, ``k_linear``, ``tau`` and the model's drift term.

    ``h_start`` is kept fixed, normally at the run's first measured HR.
    The fit minimizes the L2 residual between the model and the actual HR
    on a representative subsample of the run.

    ``model`` selects the drift term: ``pace`` has none, ``drift`` fits
    ``beta`` (bpm/min), and ``slow`` fits ``b_slope`` (bpm/min per km/h)
    with the slow time constant ``tau_d`` (min) and the gate ``v0`` (km/h)
    held at the given values.

    ``fixed`` is an optional mapping of parameter names to values that should
    not be fitted.  Fixed values must lie inside :data:`PARAM_BOUNDS`.
    Fixing ``tau`` skips the one-dimensional search.

    Samples with an observed heart rate at or above
    ``max_hr_fraction * h_max`` are excluded from the fit: the linear model
    is not valid at the ceiling, so near-maximal samples would otherwise
    distort the slope.
    """
    model = _validate_model(model, tau_d)
    ceiling = _hr_ceiling(h_max, max_hr_fraction)
    times, hr, segments = _prepare_run(
        times_min, paces_min_per_km, hr_bpm, max_points, ceiling
    )
    fixed = _validate_fixed(fixed, model)
    values = _values(h_rest, k_linear, tau, beta, b_slope, fixed)
    free = _free_parameters(model, fixed)
    tau_free = "tau" not in fixed
    h_start_si = bpm_to_hz(float(h_start))

    def fit_at_tau(tau_min):
        tau_s = min_to_s(float(tau_min))
        base, design = _design_at_tau(
            times,
            segments,
            h_start_si,
            tau_s,
            free,
            values,
            fixed,
            model,
            tau_d,
            v0,
        )
        coef = _solve([design], [hr - base], free)
        predicted = base
        if free:
            predicted = base + np.column_stack(
                [design[name] for name in free]
            ) @ coef
        return (
            float(np.sum((predicted - hr) ** 2)),
            coef,
            predicted - hr,
        )

    best, best_tau, nfev = _search_tau(
        fit_at_tau, float(values["tau"]), tau_free
    )
    return _result_from_fit(
        best, best_tau, free, values, fixed, nfev, model
    )


def fit_hr_model_pooled(
    runs,
    *,
    model="pace",
    tau_d=30.0,
    v0=10.0,
    beta=0.0,
    b_slope=0.1,
    h_max=190.0,
    max_hr_fraction=0.92,
    h_max_per_run=None,
    fixed=None,
    max_points=800,
):
    """Fit one shared parameter set to several runs.

    ``runs`` is an iterable of ``(times_min, paces_min_per_km, hr_bpm,
    h_start)`` tuples.  The model parameters are shared by all runs, while
    each run keeps its own fixed ``H_start``.  The objective pools all
    samples, so a longer run carries proportionally more weight.

    ``model``, ``tau_d``, ``v0``, ``h_max``, ``max_hr_fraction``, ``fixed``
    and the semantics of ``tau`` work as in :func:`fit_hr_model`.
    ``h_max_per_run`` optionally gives one ceiling per run, in input order.
    """
    model = _validate_model(model, tau_d)
    runs = list(runs)
    if h_max_per_run is None:
        ceilings = [_hr_ceiling(h_max, max_hr_fraction)] * len(runs)
    else:
        if len(h_max_per_run) != len(runs):
            raise ValueError(
                "h_max_per_run must have one value per run"
            )
        ceilings = [
            _hr_ceiling(value, max_hr_fraction)
            for value in h_max_per_run
        ]
    prepared = []
    for run, ceiling in zip(runs, ceilings):
        times_min, paces_min_per_km, hr_bpm, h_start = run
        times, hr, segments = _prepare_run(
            times_min, paces_min_per_km, hr_bpm, max_points, ceiling
        )
        prepared.append((times, hr, segments, bpm_to_hz(float(h_start))))
    if not prepared:
        raise ValueError("at least one run is required")

    fixed = _validate_fixed(fixed, model)
    values = _values(50.0, 6.0, 1.0, beta, b_slope, fixed)
    free = _free_parameters(model, fixed)
    tau_free = "tau" not in fixed

    def fit_at_tau(tau_min):
        tau_s = min_to_s(float(tau_min))
        bases = []
        designs = []
        targets = []
        for times, hr, segments, h_start_si in prepared:
            base, design = _design_at_tau(
                times,
                segments,
                h_start_si,
                tau_s,
                free,
                values,
                fixed,
                model,
                tau_d,
                v0,
            )
            bases.append(base)
            designs.append(design)
            targets.append(hr - base)
        coef = _solve(designs, targets, free)

        residuals = []
        for (times, hr, _segments, _h_start_si), base, design in zip(
            prepared, bases, designs
        ):
            predicted = base
            if free:
                predicted = base + np.column_stack(
                    [design[name] for name in free]
                ) @ coef
            residuals.append(predicted - hr)
        residual = np.concatenate(residuals)
        return float(np.sum(residual**2)), coef, residual

    best, best_tau, nfev = _search_tau(
        fit_at_tau, float(values["tau"]), tau_free
    )
    return _result_from_fit(
        best, best_tau, free, values, fixed, nfev, model
    )


def _hr_ceiling(h_max, max_hr_fraction):
    h_max = float(h_max)
    fraction = float(max_hr_fraction)
    if h_max <= 0:
        raise ValueError("h_max must be positive")
    if not 0.0 < fraction <= 1.0:
        raise ValueError("max_hr_fraction must be in (0, 1]")
    return h_max * fraction


def _validate_model(model, tau_d):
    if model not in MODELS:
        raise ValueError(
            f"unknown model {model!r}; choose from {', '.join(MODELS)}"
        )
    if model == "slow" and float(tau_d) <= 0:
        raise ValueError("tau_d must be positive")
    return model


def _prepare_run(
    times_min, paces_min_per_km, hr_bpm, max_points, hr_ceiling=None
):
    """Validate one run, subsample it, and build its pace segments."""
    times = np.asarray(times_min, dtype=float)
    paces = np.asarray(paces_min_per_km, dtype=float)
    hr = np.asarray(hr_bpm, dtype=float)
    if not (times.size == paces.size == hr.size):
        raise ValueError("time, pace and HR arrays must have the same size")

    mask = (
        np.isfinite(times)
        & np.isfinite(paces)
        & np.isfinite(hr)
        & (times >= 0)
        & (paces > 0)
    )
    if hr_ceiling is not None:
        mask &= hr < hr_ceiling
    times = times[mask]
    paces = paces[mask]
    hr = hr[mask]
    if times.size < 3:
        raise ValueError("at least three valid samples are required")

    order = np.argsort(times)
    times = times[order]
    paces = paces[order]
    hr = hr[order]
    if np.any(np.diff(times) <= 0):
        raise ValueError("time values must be strictly increasing")

    idx = np.unique(
        np.linspace(0, times.size - 1, min(times.size, max_points)).astype(int)
    )
    times = times[idx]
    paces = paces[idx]
    hr = hr[idx]

    segments = []
    for i in range(times.size - 1):
        dt_min = times[i + 1] - times[i]
        if dt_min <= 0:
            continue
        avg_pace = 0.5 * (paces[i] + paces[i + 1])
        segments.append((min_to_s(dt_min), pace_to_v(avg_pace)))
    if not segments:
        raise ValueError("no usable pace segments")
    return times, hr, segments


def _design_at_tau(
    times,
    segments,
    h_start_si,
    tau_s,
    free,
    values,
    fixed,
    model,
    tau_d,
    v0,
):
    """Interpolate the fixed response and free basis columns onto samples."""
    if model == "slow":
        return _design_slow(
            times,
            segments,
            h_start_si,
            tau_s,
            min_to_s(float(tau_d)),
            float(v0),
            free,
            values,
            fixed,
        )

    fixed_inf = _fixed_inf_fn(values, fixed)
    fixed_beta_si = beta_to_si(values["beta"]) if "beta" in fixed else 0.0

    t_start, h_start_basis = simulate_piecewise(
        segments, h_start_si, tau_s, _ZERO_INF, samples_per_min=2.0
    )
    t_min = s_to_min(t_start)
    base = np.interp(times, t_min, hz_to_bpm(h_start_basis))
    if fixed_inf is not None or fixed_beta_si != 0.0:
        _, h_fixed = simulate_piecewise(
            segments,
            0.0,
            tau_s,
            fixed_inf or _ZERO_INF,
            beta=fixed_beta_si,
            samples_per_min=2.0,
        )
        base = base + np.interp(times, t_min, hz_to_bpm(h_fixed))

    design = {}
    for name in free:
        basis = _basis(name, segments, tau_s)
        design[name] = np.interp(times, t_min, hz_to_bpm(basis))
    return base, design


def _design_slow(
    times,
    segments,
    h_start_si,
    tau_s,
    tau_d_s,
    v0,
    free,
    values,
    fixed,
):
    gate = lambda v: drift_rate_bpm(v, 1.0, v0)
    fixed_inf = _fixed_inf_fn(values, fixed)
    fixed_b_rate = None
    if "b_slope" in fixed:
        fixed_b_rate = (
            lambda v: beta_to_si(values["b_slope"]) * gate(v)
        )

    t_start, h_start_basis, _ = simulate_slow(
        segments,
        h_start_si,
        tau_s,
        tau_d_s,
        _ZERO_INF,
        _ZERO_INF,
        samples_per_min=2.0,
    )
    t_min = s_to_min(t_start)
    base = np.interp(times, t_min, hz_to_bpm(h_start_basis))
    if fixed_inf is not None or fixed_b_rate is not None:
        _, h_fixed, _ = simulate_slow(
            segments,
            0.0,
            tau_s,
            tau_d_s,
            fixed_inf or _ZERO_INF,
            fixed_b_rate or _ZERO_INF,
            samples_per_min=2.0,
        )
        base = base + np.interp(times, t_min, hz_to_bpm(h_fixed))

    design = {}
    for name in free:
        if name == "b_slope":
            _, basis, _ = simulate_slow(
                segments,
                0.0,
                tau_s,
                tau_d_s,
                _ZERO_INF,
                lambda v: beta_to_si(1.0) * gate(v),
                samples_per_min=2.0,
            )
        else:
            basis = _basis(name, segments, tau_s)
        design[name] = np.interp(times, t_min, hz_to_bpm(basis))
    return base, design


def _solve(designs, targets, free):
    """Solve the (pooled) linear least-squares problem for the free terms."""
    if not free:
        return np.empty(0)
    design = np.vstack(
        [
            np.column_stack([entry[name] for name in free])
            for entry in designs
        ]
    )
    target = np.concatenate(targets)
    lower = np.array([PARAM_BOUNDS[name][0] for name in free])
    upper = np.array([PARAM_BOUNDS[name][1] for name in free])
    return _bounded_least_squares(design, target, lower, upper)


def _bounded_least_squares(design, target, lower, upper):
    """Exact least squares with box constraints on a few coefficients.

    ``np.clip`` after an unconstrained solve does not give the constrained
    optimum: the remaining coefficients must be re-solved with the clamped
    ones subtracted.  With at most four coefficients, enumerating which
    ones sit on which bound is cheap and exact.
    """
    free_count = lower.size
    coef, *_ = np.linalg.lstsq(design, target, rcond=None)
    if np.all(coef >= lower - 1e-8) and np.all(coef <= upper + 1e-8):
        return np.clip(coef, lower, upper)

    best = None
    for mask in range(3**free_count):
        choice = []
        remaining = mask
        for _ in range(free_count):
            choice.append(remaining % 3)
            remaining //= 3

        fixed = {
            index: (lower[index] if side == 1 else upper[index])
            for index, side in enumerate(choice)
            if side
        }
        free = [index for index, side in enumerate(choice) if side == 0]
        candidate = np.empty(free_count)
        for index, value in fixed.items():
            candidate[index] = value
        if free:
            adjusted = target
            if fixed:
                adjusted = target - design[:, list(fixed)] @ np.array(
                    [fixed[index] for index in fixed]
                )
            solved, *_ = np.linalg.lstsq(
                design[:, free], adjusted, rcond=None
            )
            if np.any(solved < lower[free] - 1e-8) or np.any(
                solved > upper[free] + 1e-8
            ):
                continue
            for position, index in enumerate(free):
                candidate[index] = solved[position]

        sse = float(np.sum((design @ candidate - target) ** 2))
        if best is None or sse < best[0]:
            best = (sse, candidate)
    return best[1]


def _search_tau(fit_at_tau, initial_tau, tau_free):
    """Find ``tau`` (or use the fixed one) and return the best evaluation."""
    if not tau_free:
        sse, coef, model = fit_at_tau(initial_tau)
        return (sse, coef, model), initial_tau, 1

    best = None
    best_tau = float(initial_tau)
    nfev = 0
    for tau_candidate in _TAU_GRID:
        sse, coef, model = fit_at_tau(tau_candidate)
        nfev += 1
        if best is None or sse < best[0]:
            best = (sse, coef, model)
            best_tau = float(tau_candidate)

    # Refine around the best coarse value.
    lo = max(TAU_RANGE[0], best_tau / 1.5)
    hi = min(TAU_RANGE[1], best_tau * 1.5)
    for tau_candidate in np.linspace(lo, hi, _TAU_REFINE):
        sse, coef, model = fit_at_tau(tau_candidate)
        nfev += 1
        if sse < best[0]:
            best = (sse, coef, model)
            best_tau = float(tau_candidate)
    return best, best_tau, nfev


def _result_from_fit(
    best, best_tau, free, values, fixed, nfev, model
):
    _, coef, residual = best
    params = dict(values)
    params["tau"] = float(best_tau)
    for name, value in zip(free, coef):
        params[name] = float(value)
    if "beta" not in free:
        params["beta"] = (
            float(values["beta"]) if model == "drift" else 0.0
        )
    if "b_slope" not in free:
        params["b_slope"] = (
            float(values["b_slope"]) if model == "slow" else 0.0
        )

    rmse = float(np.sqrt(np.mean(residual**2)))
    mae = float(np.mean(np.abs(residual)))
    bias = float(np.mean(residual))
    tau_fixed = "tau" in fixed
    return FitResult(
        h_rest=params["h_rest"],
        k_linear=params["k_linear"],
        tau=params["tau"],
        beta=params["beta"],
        rmse=rmse,
        mae=mae,
        bias=bias,
        success=np.isfinite(rmse),
        message=(
            "fixed parameters evaluated"
            if tau_fixed and not free
            else "linear least-squares fit (tau fixed)"
            if tau_fixed
            else "grid least-squares fit"
        ),
        nfev=nfev,
        fixed=tuple(sorted(fixed)),
        b_slope=params["b_slope"],
        model=model,
    )


def _values(h_rest, k_linear, tau, beta, b_slope, fixed):
    values = {
        "h_rest": float(h_rest),
        "k_linear": float(k_linear),
        "tau": float(tau),
        "beta": float(beta),
        "b_slope": float(b_slope),
    }
    values.update(fixed)
    return values


def _free_parameters(model, fixed):
    names = ["h_rest", "k_linear"]
    if model == "drift":
        names.append("beta")
    elif model == "slow":
        names.append("b_slope")
    return [name for name in names if name not in fixed]


def _validate_fixed(fixed, model="drift"):
    """Return ``fixed`` as floats after checking names and bounds."""
    if not fixed:
        return {}
    allowed = {"h_rest", "k_linear", "tau"}
    if model in ("pace", "drift"):
        allowed.add("beta")
    if model == "slow":
        allowed.add("b_slope")

    result = {}
    for name, value in dict(fixed).items():
        if name not in allowed:
            raise ValueError(
                f"fixed parameter {name!r} is not part of the "
                f"{model} model"
            )
        number = float(value)
        lower, upper = PARAM_BOUNDS[name]
        if not lower <= number <= upper:
            raise ValueError(
                f"fixed {name}={number:g} is outside "
                f"[{lower:g}, {upper:g}]"
            )
        result[name] = number
    return result


def _fixed_inf_fn(values, fixed):
    """Steady-state forcing from the fixed ``h_rest``/``k_linear``."""
    h_rest = values["h_rest"] if "h_rest" in fixed else 0.0
    k_linear = values["k_linear"] if "k_linear" in fixed else 0.0
    if "h_rest" not in fixed and "k_linear" not in fixed:
        return None
    return lambda v: bpm_to_hz(h_rest) + k_linear_to_si(k_linear) * v


def _basis(name, segments, tau_s):
    """Unit response for one free, linearly entering parameter."""
    if name == "h_rest":
        forcing = lambda _v: bpm_to_hz(1.0)
        beta_si = 0.0
    elif name == "k_linear":
        forcing = lambda v: k_linear_to_si(1.0) * v
        beta_si = 0.0
    elif name == "beta":
        forcing = lambda _v: 0.0
        beta_si = beta_to_si(1.0)
    else:  # pragma: no cover - guarded by callers
        raise ValueError(f"cannot build a basis for {name!r}")
    _, values = simulate_piecewise(
        segments, 0.0, tau_s, forcing, beta=beta_si, samples_per_min=2.0
    )
    return values
