import numpy as np
import pytest

from synthetic import synthetic_run, synthetic_slow_run

from the_running_model.fitting import (
    _bounded_least_squares,
    fit_hr_model,
    fit_hr_model_pooled,
)


def test_fit_recovers_pace_model_parameters():
    times, paces, hr = synthetic_run()
    result = fit_hr_model(
        times,
        paces,
        hr,
        h_start=70.0,
        h_rest=55.0,
        k_linear=5.0,
        tau=0.8,
    )
    assert result.success
    assert result.rmse < 0.05
    assert result.h_rest == pytest.approx(50.0, abs=0.5)
    assert result.k_linear == pytest.approx(6.0, abs=0.2)
    assert result.tau == pytest.approx(0.5, abs=0.02)
    assert result.beta == 0.0


def test_fit_recovers_drift_parameters():
    times, paces, hr = synthetic_run(beta=0.2)
    result = fit_hr_model(
        times,
        paces,
        hr,
        h_start=70.0,
        h_rest=55.0,
        k_linear=5.0,
        tau=0.8,
        beta=0.05,
        model="drift",
    )
    assert result.success
    assert result.rmse < 0.05
    assert result.beta == pytest.approx(0.2, abs=0.02)
    assert result.h_rest == pytest.approx(50.0, abs=0.8)
    assert result.k_linear == pytest.approx(6.0, abs=0.3)
    assert result.tau == pytest.approx(0.5, abs=0.03)


def test_fixed_h_rest_is_held():
    times, paces, hr = synthetic_run()
    result = fit_hr_model(
        times,
        paces,
        hr,
        h_start=70.0,
        h_rest=50.0,
        k_linear=5.0,
        tau=0.8,
        fixed={"h_rest": 50.0},
    )
    assert result.success
    assert result.fixed == ("h_rest",)
    assert result.h_rest == 50.0
    assert result.k_linear == pytest.approx(6.0, abs=0.2)
    assert result.tau == pytest.approx(0.5, abs=0.02)
    assert result.rmse < 0.05


def test_fixed_tau_uses_a_single_solve():
    times, paces, hr = synthetic_run()
    result = fit_hr_model(
        times,
        paces,
        hr,
        h_start=70.0,
        h_rest=55.0,
        k_linear=5.0,
        tau=0.5,
        fixed={"tau": 0.5},
    )
    assert result.nfev == 1
    assert result.tau == 0.5
    assert result.h_rest == pytest.approx(50.0, abs=0.5)
    assert result.k_linear == pytest.approx(6.0, abs=0.2)


def test_fixed_tau_is_optimised_when_left_free():
    times, paces, hr = synthetic_run(tau=0.7)
    result = fit_hr_model(
        times,
        paces,
        hr,
        h_start=70.0,
        h_rest=55.0,
        k_linear=5.0,
        tau=0.2,
    )
    assert result.tau == pytest.approx(0.7, abs=0.03)
    assert result.nfev > 1


def test_fixed_beta_zero_removes_drift():
    times, paces, hr = synthetic_run()
    result = fit_hr_model(
        times,
        paces,
        hr,
        h_start=70.0,
        h_rest=55.0,
        k_linear=5.0,
        tau=0.8,
        model="drift",
        fixed={"beta": 0.0},
    )
    assert result.beta == 0.0
    assert result.fixed == ("beta",)
    assert result.rmse < 0.05


def test_all_parameters_fixed_only_evaluates():
    times, paces, hr = synthetic_run()
    result = fit_hr_model(
        times,
        paces,
        hr,
        h_start=70.0,
        h_rest=50.0,
        k_linear=6.0,
        tau=0.5,
        fixed={"h_rest": 50.0, "k_linear": 6.0, "tau": 0.5, "beta": 0.0},
    )
    assert result.nfev == 1
    assert result.rmse < 0.05
    assert set(result.fixed) == {"h_rest", "k_linear", "tau", "beta"}


def test_unknown_or_out_of_bounds_fixed_parameter_is_rejected():
    times, paces, hr = synthetic_run()
    kwargs = dict(
        h_start=70.0, h_rest=50.0, k_linear=6.0, tau=0.5
    )
    with pytest.raises(ValueError, match="not part of the"):
        fit_hr_model(times, paces, hr, fixed={"nope": 1.0}, **kwargs)
    with pytest.raises(ValueError, match="outside"):
        fit_hr_model(times, paces, hr, fixed={"h_rest": 500.0}, **kwargs)


def test_fit_ignores_non_finite_samples():
    times, paces, hr = synthetic_run()
    hr = hr.copy()
    hr[::10] = np.nan
    result = fit_hr_model(
        times,
        paces,
        hr,
        h_start=70.0,
        h_rest=55.0,
        k_linear=5.0,
        tau=0.8,
    )
    assert result.success
    assert result.h_rest == pytest.approx(50.0, abs=0.6)


def _pooled_runs(**params):
    runs = []
    for h_start, pace in ((70.0, 4.5), (85.0, 5.5), (65.0, 6.0)):
        times, paces, hr = synthetic_run(
            h_start=h_start, pace=pace, **params
        )
        runs.append((times, paces, hr, h_start))
    return runs


def test_pooled_fit_recovers_shared_parameters():
    result = fit_hr_model_pooled(_pooled_runs())
    assert result.success
    assert result.rmse < 0.05
    assert result.h_rest == pytest.approx(50.0, abs=0.5)
    assert result.k_linear == pytest.approx(6.0, abs=0.2)
    assert result.tau == pytest.approx(0.5, abs=0.02)
    assert result.beta == 0.0


def test_pooled_fit_recovers_drift_parameter():
    result = fit_hr_model_pooled(
        _pooled_runs(beta=0.2), model="drift"
    )
    assert result.rmse < 0.05
    assert result.beta == pytest.approx(0.2, abs=0.02)
    assert result.h_rest == pytest.approx(50.0, abs=0.8)


def test_pooled_fit_holds_fixed_parameters():
    result = fit_hr_model_pooled(
        _pooled_runs(), fixed={"h_rest": 50.0}
    )
    assert result.fixed == ("h_rest",)
    assert result.h_rest == 50.0
    assert result.k_linear == pytest.approx(6.0, abs=0.2)
    assert result.tau == pytest.approx(0.5, abs=0.02)


def test_pooled_fit_with_fixed_tau_uses_one_solve():
    result = fit_hr_model_pooled(
        _pooled_runs(), fixed={"tau": 0.5}
    )
    assert result.nfev == 1
    assert result.tau == 0.5
    assert result.h_rest == pytest.approx(50.0, abs=0.5)


def test_pooled_fit_handles_unequal_run_lengths():
    short = synthetic_run(h_start=70.0, pace=4.5, duration=10.0)
    long = synthetic_run(h_start=85.0, pace=5.8, duration=90.0)
    result = fit_hr_model_pooled(
        [
            (*short, 70.0),
            (*long, 85.0),
        ]
    )
    assert result.rmse < 0.05
    assert result.h_rest == pytest.approx(50.0, abs=0.8)
    assert result.k_linear == pytest.approx(6.0, abs=0.3)


def test_pooled_fit_requires_runs():
    with pytest.raises(ValueError, match="at least one run"):
        fit_hr_model_pooled([])


def test_bounded_least_squares_does_not_just_clip():
    design = np.array([[1.0, 1.0], [1.0, 1.01]])
    target = np.array([100.0, 100.0])
    coef = _bounded_least_squares(
        design, target, np.array([20.0, 0.0]), np.array([120.0, 30.0])
    )
    assert 20.0 <= coef[0] <= 120.0
    assert 0.0 <= coef[1] <= 30.0
    assert np.sum((design @ coef - target) ** 2) < 1.0


def test_fit_on_a_steady_fast_run():
    times, paces, hr = synthetic_run(
        h_rest=70.0,
        k_linear=5.6,
        h_start=175.0,
        pace=3.2,
        swing=0.15,
        duration=20.0,
    )
    result = fit_hr_model(
        times,
        paces,
        hr,
        h_start=175.0,
        h_rest=50.0,
        k_linear=6.0,
        tau=0.5,
    )
    assert result.success
    assert result.rmse < 0.1


def test_slow_fit_recovers_parameters():
    times, paces, hr = synthetic_slow_run(
        b_slope=0.2, tau_d=20.0, v0=9.0, duration=45.0
    )
    result = fit_hr_model(
        times,
        paces,
        hr,
        h_start=70.0,
        h_rest=55.0,
        k_linear=5.0,
        tau=0.8,
        b_slope=0.1,
        model="slow",
        tau_d=20.0,
        v0=9.0,
    )
    assert result.success
    assert result.rmse < 0.05
    assert result.h_rest == pytest.approx(50.0, abs=0.5)
    assert result.k_linear == pytest.approx(6.0, abs=0.2)
    assert result.tau == pytest.approx(0.5, abs=0.02)
    assert result.b_slope == pytest.approx(0.2, abs=0.01)


def test_slow_fit_without_drift_matches_pace_model():
    times, paces, hr = synthetic_slow_run(
        b_slope=0.0, tau_d=20.0, v0=9.0, duration=40.0
    )
    kwargs = dict(h_start=70.0, h_rest=55.0, k_linear=5.0, tau=0.8)
    slow = fit_hr_model(
        times, paces, hr, model="slow", tau_d=20.0, v0=9.0, **kwargs
    )
    pace = fit_hr_model(times, paces, hr, model="pace", **kwargs)
    assert slow.b_slope == 0.0
    assert slow.h_rest == pytest.approx(pace.h_rest, abs=0.2)
    assert slow.k_linear == pytest.approx(pace.k_linear, abs=0.1)
    assert slow.tau == pytest.approx(pace.tau, abs=0.02)


def test_slow_fit_holds_fixed_slope_and_tau():
    times, paces, hr = synthetic_slow_run(
        b_slope=0.2, tau_d=20.0, v0=9.0, duration=45.0
    )
    result = fit_hr_model(
        times,
        paces,
        hr,
        h_start=70.0,
        h_rest=55.0,
        k_linear=5.0,
        tau=0.5,
        fixed={"b_slope": 0.2, "tau": 0.5},
        model="slow",
        tau_d=20.0,
        v0=9.0,
    )
    assert result.nfev == 1
    assert result.b_slope == 0.2
    assert result.tau == 0.5
    assert result.rmse < 0.05


def test_pooled_slow_fit_recovers_shared_parameters():
    runs = []
    for h_start, pace in ((70.0, 4.5), (85.0, 5.5), (65.0, 6.0)):
        times, paces, hr = synthetic_slow_run(
            h_start=h_start, pace=pace, b_slope=0.2, tau_d=20.0, v0=9.0
        )
        runs.append((times, paces, hr, h_start))
    result = fit_hr_model_pooled(
        runs, model="slow", tau_d=20.0, v0=9.0
    )
    assert result.rmse < 0.05
    assert result.h_rest == pytest.approx(50.0, abs=0.8)
    assert result.k_linear == pytest.approx(6.0, abs=0.3)
    assert result.b_slope == pytest.approx(0.2, abs=0.02)


def test_slow_model_validates_its_inputs():
    times, paces, hr = synthetic_slow_run()
    kwargs = dict(h_start=70.0, h_rest=55.0, k_linear=5.0, tau=0.8)
    with pytest.raises(ValueError, match="tau_d"):
        fit_hr_model(times, paces, hr, model="slow", tau_d=0.0, **kwargs)
    with pytest.raises(ValueError, match="not part of the"):
        fit_hr_model(
            times,
            paces,
            hr,
            model="slow",
            fixed={"beta": 0.0},
            **kwargs,
        )


def test_fit_excludes_samples_at_the_hr_ceiling():
    times, paces, hr = synthetic_run()
    hr = hr.copy()
    hr[-50:] = 185.0  # above 0.92 * 190 bpm
    result = fit_hr_model(
        times,
        paces,
        hr,
        h_start=70.0,
        h_rest=55.0,
        k_linear=5.0,
        tau=0.8,
        h_max=190.0,
        max_hr_fraction=0.92,
    )
    assert result.success
    assert result.h_rest == pytest.approx(50.0, abs=0.8)
    assert result.k_linear == pytest.approx(6.0, abs=0.3)

    with pytest.raises(ValueError, match="valid samples"):
        fit_hr_model(
            times,
            paces,
            np.full_like(hr, 185.0),
            h_start=70.0,
            h_rest=55.0,
            k_linear=5.0,
            tau=0.8,
            h_max=190.0,
            max_hr_fraction=0.92,
        )


def test_fit_validates_the_hr_ceiling_settings():
    times, paces, hr = synthetic_run()
    kwargs = dict(h_start=70.0, h_rest=55.0, k_linear=5.0, tau=0.8)
    with pytest.raises(ValueError, match="h_max"):
        fit_hr_model(times, paces, hr, h_max=0.0, **kwargs)
    with pytest.raises(ValueError, match="max_hr_fraction"):
        fit_hr_model(
            times, paces, hr, h_max=190.0, max_hr_fraction=0.0, **kwargs
        )
