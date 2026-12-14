import pytest

from the_running_model.units import (
    beta_to_si,
    bpm_to_hz,
    hz_to_bpm,
    k_linear_to_si,
    k_sat_to_si,
    k_to_excess_beats_per_km,
    k_to_metres_per_excess_beat,
    min_to_s,
    pace_to_kmh,
    pace_to_v,
    s_to_min,
    v_to_pace,
)


def test_heart_rate_roundtrip():
    assert hz_to_bpm(bpm_to_hz(150.0)) == pytest.approx(150.0)


def test_time_roundtrip():
    assert s_to_min(min_to_s(42.0)) == pytest.approx(42.0)


def test_pace_speed_roundtrip():
    assert pace_to_kmh(4.0) == pytest.approx(15.0)
    assert v_to_pace(pace_to_v(4.0)) == pytest.approx(4.0)


def test_model_parameter_conversions():
    # 6 bpm per km/h = 6 * 3.6 bpm per m/s = 6 * 3.6 / 60 Hz per m/s
    assert k_linear_to_si(6.0) == pytest.approx(6.0 * 3.6 / 60.0)
    assert k_sat_to_si(0.1) == pytest.approx(0.36)
    assert beta_to_si(60.0) == pytest.approx(60.0 / 3600.0)


def test_excess_beat_units():
    # 6 bpm per km/h is 360 excess beats per km, i.e. 2.78 m per beat.
    assert k_to_excess_beats_per_km(6.0) == pytest.approx(360.0)
    assert k_to_metres_per_excess_beat(6.0) == pytest.approx(2.7778, abs=1e-4)
    assert (
        1000.0 / k_to_excess_beats_per_km(6.0)
        == pytest.approx(k_to_metres_per_excess_beat(6.0))
    )
    assert k_to_metres_per_excess_beat(0.0) == float("inf")
