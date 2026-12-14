"""Heart-rate model equations, evaluated in SI units.

Heart rate is in Hz, velocity in m/s, time in s, ``beta`` in Hz/s,
``tau`` in s, ``k_linear`` in Hz per (m/s) and ``k_sat`` in s/m.
The UI converts runner units (bpm, min/km, min) at the boundary.
"""

from __future__ import annotations

import numpy as np


def h_inf_linear(v, h_rest, k_linear):
    """Linear steady-state heart rate: ``H_rest + k_linear * v``."""
    return h_rest + k_linear * v


def h_inf_saturating(v, h_rest, h_max, k_sat):
    """Saturating steady-state heart rate approaching ``h_max``."""
    return h_rest + (h_max - h_rest) * (1.0 - np.exp(-k_sat * v))


def steady_state(v, h_rest, k_linear, h_max, k_sat, *, saturating=False):
    """Steady-state heart rate for a velocity.

    This is the equilibrium solution of ``dH/dt = (H_inf(v) - H) / tau``.
    """
    if saturating:
        return h_inf_saturating(v, h_rest, h_max, k_sat)
    return h_inf_linear(v, h_rest, k_linear)


def exponential(t, h_start, h_target, tau):
    """Analytic response to a constant asymptote ``h_target``."""
    return h_target - (h_target - h_start) * np.exp(-t / tau)


def drift_response(t, h_start, h_inf_base, beta, tau):
    """Analytic response to ``H_inf(t) = h_inf_base + beta * t``.

    Solves ``dH/dt = (h_inf_base + beta * t - H) / tau`` with ``H(0) =
    h_start`` for a constant velocity.
    """
    return (
        h_inf_base
        + beta * (t - tau)
        + (h_start - h_inf_base + beta * tau) * np.exp(-t / tau)
    )


def drift_asymptote(t, h_inf_base, beta):
    """Drifting asymptote ``h_inf_base + beta * t``."""
    return h_inf_base + beta * t


def simulate_piecewise(
    segments, h_start, tau, h_inf_fn, beta=0.0, samples_per_min=20.0
):
    """Simulate piecewise-constant velocity segments exactly.

    ``segments`` is an iterable of ``(duration_s, velocity_m_s)`` pairs.
    ``h_inf_fn(velocity)`` returns the steady-state heart rate for a
    velocity.  Within a segment the ODE
    ``dH/dt = (H_inf + beta * t - H) / tau`` has the exact solution used
    here, so no numerical integration is needed.  The returned time is in
    seconds.
    """
    segments = list(segments)
    if not segments:
        raise ValueError("at least one segment is required")
    if tau <= 0:
        raise ValueError("tau must be positive")

    times = []
    values = []
    t0 = 0.0
    h = h_start
    first = True
    for duration_s, v in segments:
        if duration_s <= 0:
            continue
        nr_points = max(
            2, int(np.ceil(duration_s / 60.0 * samples_per_min)) + 1
        )
        tt = np.linspace(0.0, duration_s, nr_points)
        h_inf = h_inf_fn(v)
        if beta == 0.0:
            hh = h_inf + (h - h_inf) * np.exp(-tt / tau)
        else:
            hh = (
                h_inf
                + beta * (t0 + tt - tau)
                + (h - h_inf - beta * (t0 - tau)) * np.exp(-tt / tau)
            )
        if not first:
            # The previous segment already contains the shared boundary.
            tt = tt[1:]
            hh = hh[1:]
        times.append(t0 + tt)
        values.append(hh)
        h = hh[-1]
        t0 += duration_s
        first = False

    if not times:
        raise ValueError("at least one positive-duration segment is required")
    return np.concatenate(times), np.concatenate(values)


def drift_rate_bpm(v, b_slope, v0):
    """Pace-gated drift rate in bpm/min for velocity ``v`` in m/s.

    ``b_slope`` is bpm/min per km/h and ``v0`` is the threshold in km/h;
    drift is zero at or below the threshold.
    """
    return b_slope * np.maximum(0.0, np.asarray(v) * 3.6 - v0)


def simulate_slow(
    segments, h_start, tau, tau_d, h_inf_fn, drift_fn, samples_per_min=20.0
):
    """Simulate a fast heart-rate response with a slow drift state.

    The two coupled linear states are

    ``dD/dt = drift_fn(v) - D / tau_d`` and
    ``dH/dt = (h_inf_fn(v) + D - H) / tau``.

    All values are in SI units: heart rate in Hz, time in s, and
    ``drift_fn`` returns the drift rate in Hz/s.  ``segments`` is an iterable
    of ``(duration_s, velocity_m_s)`` pairs.  Returns ``(t, H, D)``.
    """
    segments = list(segments)
    if not segments:
        raise ValueError("at least one segment is required")
    if tau <= 0 or tau_d <= 0:
        raise ValueError("tau and tau_d must be positive")

    times = []
    hr_values = []
    drift_values = []
    t0 = 0.0
    h = h_start
    d = 0.0
    first = True
    for duration_s, v in segments:
        if duration_s <= 0:
            continue
        nr_points = max(
            2, int(np.ceil(duration_s / 60.0 * samples_per_min)) + 1
        )
        tt = np.linspace(0.0, duration_s, nr_points)
        h_inf = h_inf_fn(v)
        offset = drift_fn(v) * tau_d
        exp_h = np.exp(-tt / tau)
        exp_d = np.exp(-tt / tau_d)
        drift = offset + (d - offset) * exp_d
        if abs(tau - tau_d) <= 1e-9 * max(tau, tau_d):
            coupling = (tt / tau) * exp_h
        else:
            coupling = tau_d / (tau_d - tau) * (exp_d - exp_h)
        hr = (
            h_inf
            + offset
            + (h - h_inf - offset) * exp_h
            + (d - offset) * coupling
        )
        if not first:
            # The previous segment already contains the shared boundary.
            tt = tt[1:]
            hr = hr[1:]
            drift = drift[1:]
        times.append(t0 + tt)
        hr_values.append(hr)
        drift_values.append(drift)
        h = hr[-1]
        d = drift[-1]
        t0 += duration_s
        first = False

    if not times:
        raise ValueError("at least one positive-duration segment is required")
    return (
        np.concatenate(times),
        np.concatenate(hr_values),
        np.concatenate(drift_values),
    )


def hr_error_metrics(model_hr, actual_hr):
    """Return RMSE, MAE and bias (model - actual) in bpm.

    Non-finite samples are ignored.  RMSE is the L2-style error that is
    natural for a later least-squares parameter fit; MAE and bias give a
    quick sense of typical error and systematic offset.
    """
    model = np.asarray(model_hr, dtype=float)
    actual = np.asarray(actual_hr, dtype=float)
    if model.shape != actual.shape:
        raise ValueError("model and actual arrays must have the same shape")
    mask = np.isfinite(model) & np.isfinite(actual)
    residual = model[mask] - actual[mask]
    if residual.size == 0:
        raise ValueError("no finite model/actual pairs")
    rmse = float(np.sqrt(np.mean(residual**2)))
    mae = float(np.mean(np.abs(residual)))
    bias = float(np.mean(residual))
    return rmse, mae, bias


def h_inf_linear_capped(v, h_rest, k_linear, h_max):
    """Linear steady-state HR capped at the maximal heart rate."""
    return np.minimum(h_max, h_inf_linear(v, h_rest, k_linear))


def drift_reserve_factor(v, h_rest, k_linear, h_max, onset=0.92):
    """Drift scaling near the maximal heart rate.

    The factor is one while the linear asymptote stays below
    ``onset * h_max``, then falls linearly to zero at ``h_max``.  It
    suppresses cardiac drift only in the top part of the heart-rate reserve,
    which is also where the fit excludes samples.  All arguments are in SI
    units.
    """
    h_max = float(h_max)
    if h_max <= 0:
        return 0.0
    onset = float(np.clip(onset, 0.0, 1.0))
    threshold = onset * h_max
    base = h_inf_linear(v, h_rest, k_linear)
    if base <= threshold:
        return 1.0
    if base >= h_max:
        return 0.0
    denominator = h_max - threshold
    if denominator <= 0:
        return 0.0
    return float((h_max - base) / denominator)
