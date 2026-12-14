import numpy as np
import pytest

from the_running_model.models import (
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
    steady_state,
)


def test_linear_steady_state():
    assert h_inf_linear(2.0, 1.0, 0.1) == pytest.approx(1.2)
    assert steady_state(2.0, 1.0, 0.1, 3.0, 0.5) == pytest.approx(1.2)


def test_saturating_steady_state_bounds():
    h_rest, h_max, k_sat = 1.0, 3.0, 0.5
    assert h_inf_saturating(0.0, h_rest, h_max, k_sat) == pytest.approx(h_rest)
    assert h_inf_saturating(100.0, h_rest, h_max, k_sat) == pytest.approx(
        h_max, abs=1e-6
    )
    assert steady_state(
        2.0, h_rest, 0.0, h_max, k_sat, saturating=True
    ) == pytest.approx(h_inf_saturating(2.0, h_rest, h_max, k_sat))


def test_exponential_starts_at_start_and_approaches_target():
    t = np.array([0.0, 1.0, 10.0, 100.0])
    H = exponential(t, h_start=1.5, h_target=2.5, tau=1.0)
    assert H[0] == pytest.approx(1.5)
    assert np.all(np.diff(H) > 0)
    assert H[-1] == pytest.approx(2.5, abs=1e-6)


def test_drift_response_matches_exponential_without_drift():
    t = np.linspace(0.0, 5.0, 11)
    with_drift = drift_response(
        t, h_start=1.5, h_inf_base=2.5, beta=0.0, tau=1.0
    )
    without_drift = exponential(t, h_start=1.5, h_target=2.5, tau=1.0)
    np.testing.assert_allclose(with_drift, without_drift)


def test_drift_response_satisfies_ode():
    t = np.linspace(0.0, 5.0, 101)
    h_start, h_inf_base, beta, tau = 1.5, 2.5, 0.05, 1.0
    H = drift_response(t, h_start, h_inf_base, beta, tau)
    assert H[0] == pytest.approx(h_start)
    # The exact solution must satisfy dH/dt = (H_inf(t) - H) / tau.
    # Use interior points so the finite difference is centred.
    dH = np.gradient(H, t)[1:-1]
    rhs = ((drift_asymptote(t, h_inf_base, beta) - H) / tau)[1:-1]
    np.testing.assert_allclose(dH, rhs, atol=1e-3)


def test_piecewise_single_segment_matches_exponential():
    h_start, h_inf, tau = 1.5, 2.5, 1.0
    t, H = simulate_piecewise(
        [(5.0, 0.0)], h_start, tau, lambda _v: h_inf, samples_per_min=100
    )
    expected = exponential(t, h_start, h_inf, tau)
    np.testing.assert_allclose(H, expected)


def test_piecewise_multiple_segments_are_continuous():
    segments = [(10.0, 2.0), (5.0, 4.0), (10.0, 2.0)]
    t, H = simulate_piecewise(
        segments, h_start=1.0, tau=0.5, h_inf_fn=lambda v: 1.0 + 0.2 * v
    )
    assert t[0] == 0.0
    assert t[-1] == pytest.approx(sum(duration for duration, _ in segments))
    assert np.all(np.diff(t) > 0)
    assert np.all(np.isfinite(H))
    # No jump larger than a normal step; the curve stays continuous.
    assert np.max(np.abs(np.diff(H))) < 1.0


def test_piecewise_with_drift_matches_analytic_solution():
    h_start, h_inf_base, beta, tau = 1.5, 2.5, 0.05, 1.0
    t, H = simulate_piecewise(
        [(5.0, 0.0)],
        h_start,
        tau,
        lambda _v: h_inf_base,
        beta=beta,
        samples_per_min=100,
    )
    expected = drift_response(t, h_start, h_inf_base, beta, tau)
    np.testing.assert_allclose(H, expected)


def test_hr_error_metrics():
    rmse, mae, bias = hr_error_metrics([1.0, 2.0, 3.0], [1.0, 1.0, 1.0])
    assert rmse == pytest.approx(np.sqrt(5.0 / 3.0))
    assert mae == pytest.approx(1.0)
    assert bias == pytest.approx(1.0)


def test_hr_error_metrics_ignores_nan():
    rmse, mae, bias = hr_error_metrics(
        [1.0, np.nan, 3.0], [1.0, 5.0, 1.0]
    )
    assert rmse == pytest.approx(np.sqrt(2.0))
    assert mae == pytest.approx(1.0)
    assert bias == pytest.approx(1.0)



def test_drift_rate_is_gated_by_pace():
    v = np.array([2.0, 3.0, 3.6])  # 7.2, 10.8 and 12.96 km/h
    rates = drift_rate_bpm(v, b_slope=0.2, v0=10.0)
    np.testing.assert_allclose(rates, [0.0, 0.16, 0.592])


def test_slow_without_drift_matches_piecewise():
    segments = [(10.0, 3.0), (5.0, 5.0), (10.0, 3.0)]
    t_ref, h_ref = simulate_piecewise(
        segments, 1.0, 0.5, lambda v: 1.5 + 0.1 * v
    )
    t, h, d = simulate_slow(
        segments, 1.0, 0.5, 20.0, lambda v: 1.5 + 0.1 * v, lambda _v: 0.0
    )
    np.testing.assert_allclose(t, t_ref)
    np.testing.assert_allclose(h, h_ref)
    np.testing.assert_allclose(d, 0.0)


def test_slow_saturates_at_the_drift_offset():
    h_inf, tau, tau_d, rate = 2.0, 0.5, 3.0, 0.01
    t, h, d = simulate_slow(
        [(1800.0, 0.0)],
        1.0,
        tau,
        tau_d,
        lambda _v: h_inf,
        lambda _v: rate,
        samples_per_min=20,
    )
    assert d[-1] == pytest.approx(rate * tau_d, rel=1e-4)
    assert h[-1] == pytest.approx(h_inf + rate * tau_d, rel=1e-4)


def test_slow_solution_satisfies_both_odes():
    h_start, tau, tau_d, h_inf, rate = 1.0, 0.5, 3.0, 2.0, 0.01
    t, h, d = simulate_slow(
        [(20.0, 0.0)],
        h_start,
        tau,
        tau_d,
        lambda _v: h_inf,
        lambda _v: rate,
        samples_per_min=6000,
    )
    dh = np.gradient(h, t)
    dd = np.gradient(d, t)
    inner = t > 0.5
    np.testing.assert_allclose(
        dh[inner], ((h_inf + d - h) / tau)[inner], atol=1e-4
    )
    np.testing.assert_allclose(
        dd[inner], (rate - d / tau_d)[inner], atol=1e-6
    )


def test_slow_drift_decays_in_recovery():
    # 10 min hard, then 10 min easy; drift is gated at the easy pace.
    segments = [(600.0, 4.0), (600.0, 2.0)]
    t, h, d = simulate_slow(
        segments,
        1.0,
        0.5,
        3.0,
        lambda v: 1.0 + 0.2 * v,
        lambda v: drift_rate_bpm(v, 0.2, 10.0) / 60.0,
        samples_per_min=20,
    )
    work_end = 600.0
    d_work = np.interp(work_end, t, d)
    assert d_work > 0.0
    assert d[-1] < d_work
    assert np.all(np.diff(d[t > work_end + 60.0]) <= 1e-12)


def test_slow_accepts_equal_time_constants():
    t, h, d = simulate_slow(
        [(10.0, 0.0)], 1.0, 1.0, 1.0, lambda _v: 2.0, lambda _v: 0.01
    )
    assert np.all(np.isfinite(h))
    assert np.all(np.isfinite(d))


def test_slow_requires_positive_time_constants():
    with pytest.raises(ValueError):
        simulate_slow(
            [(10.0, 0.0)], 1.0, 0.0, 1.0, lambda _v: 2.0, lambda _v: 0.0
        )
    with pytest.raises(ValueError):
        simulate_slow(
            [(10.0, 0.0)], 1.0, 1.0, 0.0, lambda _v: 2.0, lambda _v: 0.0
        )


def test_linear_asymptote_is_capped_at_max_hr():
    assert h_inf_linear_capped(0.0, 1.0, 0.1, 3.0) == pytest.approx(1.0)
    assert h_inf_linear_capped(100.0, 1.0, 0.1, 3.0) == pytest.approx(3.0)


def test_drift_reserve_factor_only_acts_near_max_hr():
    # Zero rest, 1 Hz per m/s, 10 Hz max: scaling starts at 0.8 * 10 Hz.
    assert drift_reserve_factor(0.0, 0.0, 1.0, 10.0) == pytest.approx(1.0)
    assert drift_reserve_factor(4.0, 0.0, 1.0, 10.0) == pytest.approx(1.0)
    assert drift_reserve_factor(8.0, 0.0, 1.0, 10.0) == pytest.approx(1.0)
    assert drift_reserve_factor(9.2, 0.0, 1.0, 10.0) == pytest.approx(1.0)
    assert drift_reserve_factor(9.6, 0.0, 1.0, 10.0) == pytest.approx(0.5)
    assert drift_reserve_factor(11.0, 0.0, 1.0, 10.0) == pytest.approx(0.0)
    # A different onset moves the start of the scaling.
    assert drift_reserve_factor(
        6.0, 0.0, 1.0, 10.0, onset=0.5
    ) == pytest.approx(0.8)
