from datetime import datetime, timezone

import numpy as np
import pytest

from fit_builder import build_fit

from the_running_model.data import (
    REQUIRED_COLUMNS,
    RUN_COLUMNS,
    is_fit_payload,
    parse_run_csv,
    parse_run_file,
    parse_run_fit,
    parse_steady_state_csv,
)


def test_parse_standard_columns():
    data = parse_steady_state_csv(
        b"pace_min_per_km,hr_bpm\n6.0,130\n5.0,150\n"
    )
    assert data.size == 2
    assert data.pace.tolist() == [6.0, 5.0]
    assert data.hr.tolist() == [130.0, 150.0]


def test_parse_aliases_and_extra_columns():
    data = parse_steady_state_csv(
        b"Pace (min/km);Heart Rate (bpm);note\n6.0;130;easy\n5.0;150;hard\n"
    )
    assert data.pace.tolist() == [6.0, 5.0]
    assert data.hr.tolist() == [130.0, 150.0]


def test_parse_utf8_bom():
    data = parse_steady_state_csv(
        "\ufeffpace,hr\n6.0,130\n".encode("utf-8")
    )
    assert data.size == 1


def test_missing_columns_names_expected_format():
    with pytest.raises(ValueError, match=REQUIRED_COLUMNS):
        parse_steady_state_csv(b"foo,bar\n1,2\n")


def test_non_numeric_value_reports_row():
    with pytest.raises(ValueError, match="row 3"):
        parse_steady_state_csv(b"pace,hr\n6.0,130\n5.0,oops\n")


def test_non_positive_values_rejected():
    with pytest.raises(ValueError, match="positive"):
        parse_steady_state_csv(b"pace,hr\n6.0,130\n0,150\n")


def test_parse_run_csv():
    data = parse_run_csv(
        b"time,pace,hr\n0,5.5,50\n10,5.0,140\n20,4.5,160\n"
    )
    assert data.size == 3
    assert data.time_min.tolist() == [0.0, 10.0, 20.0]
    assert data.pace.tolist() == [5.5, 5.0, 4.5]
    assert data.hr.tolist() == [50.0, 140.0, 160.0]
    assert data.duration_min == 20.0


def test_parse_run_csv_sorts_and_normalises_time():
    data = parse_run_csv(b"time,pace,hr\n10,5.0,140\n0,5.5,50\n5,5.2,100\n")
    assert data.time_min.tolist() == [0.0, 5.0, 10.0]
    assert data.pace.tolist() == [5.5, 5.2, 5.0]


def test_parse_run_csv_seconds_column():
    data = parse_run_csv(b"time_s,pace,hr\n0,5.5,50\n600,5.0,140\n")
    assert data.time_min.tolist() == [0.0, 10.0]


def test_parse_run_csv_requires_three_columns():
    with pytest.raises(ValueError, match=RUN_COLUMNS):
        parse_run_csv(b"time,pace\n0,5.5\n1,5.0\n")


def test_parse_run_csv_rejects_duplicate_times():
    with pytest.raises(ValueError, match="strictly increasing"):
        parse_run_csv(b"time,pace,hr\n0,5.5,50\n0,5.0,140\n")


def test_parse_run_csv_rejects_non_numeric():
    with pytest.raises(ValueError, match="row 3"):
        parse_run_csv(b"time,pace,hr\n0,5.5,50\n1,oops,140\n")


def test_parse_garmin_export():
    data = parse_run_csv(
        b"Duration,Distance,HeartRate,OriginalPace,CalculatedGradeAdjustedPace\n"
        b"0,0.0,70,400,420\n"
        b"1,0.002,80,350,360\n"
        b"1,0.004,90,300,310\n"
    )
    assert data.size == 3
    assert data.time_min.tolist() == pytest.approx([0.0, 1 / 60, 2 / 60])
    assert data.pace.tolist() == pytest.approx([400 / 60, 350 / 60, 300 / 60])
    assert data.pace_grade_adjusted.tolist() == pytest.approx(
        [420 / 60, 360 / 60, 310 / 60]
    )
    assert data.hr.tolist() == pytest.approx([70.0, 80.0, 90.0])
    assert data.total_km == pytest.approx(0.004)
    assert data.pace_for(True).tolist() == pytest.approx(
        [420 / 60, 360 / 60, 310 / 60]
    )
    assert data.pace_for(False).tolist() == pytest.approx(
        [400 / 60, 350 / 60, 300 / 60]
    )


def test_parse_garmin_export_interpolates_missing_values():
    data = parse_run_csv(
        b"Duration,Distance,HeartRate,OriginalPace\n"
        b"0,0.0,70,400\n"
        b"1,0.002,, \n"
        b"1,0.004,90,300\n"
    )
    assert data.hr.tolist() == pytest.approx([70.0, 80.0, 90.0])
    assert data.pace.tolist() == pytest.approx([400 / 60, 350 / 60, 300 / 60])


def test_parse_garmin_export_cumulative_duration():
    data = parse_run_csv(
        b"Duration,Distance,HeartRate,OriginalPace\n"
        b"0,0.0,70,400\n"
        b"1,0.002,80,350\n"
        b"2,0.004,90,300\n"
    )
    assert data.time_min.tolist() == pytest.approx([0.0, 1 / 60, 2 / 60])


def _flat_records(count=60, speed=3.0, hr0=100, altitude=100.0):
    return [
        {
            "timestamp": 1_000_000_000 + i,
            "distance": speed * i,
            "speed": speed,
            "altitude": altitude,
            "heart_rate": hr0 + i,
        }
        for i in range(count)
    ]


def test_fit_payload_detection():
    assert is_fit_payload(build_fit(_flat_records(3)))
    assert not is_fit_payload(b"time,pace,hr\n0,5.5,50\n")


def test_parse_fit_records():
    data = parse_run_fit(build_fit(_flat_records(60)))
    assert data.size == 60
    assert data.time_min[-1] == pytest.approx(59 / 60)
    assert np.allclose(data.pace, 60 / (3.0 * 3.6))
    assert data.hr[0] == pytest.approx(100.0)
    assert data.hr[-1] == pytest.approx(159.0)
    assert data.total_km == pytest.approx(3.0 * 59 / 1000)
    assert data.source == "uploaded FIT"


def test_parse_fit_flat_gap_matches_recorded_pace():
    data = parse_run_fit(build_fit(_flat_records(60)))
    assert data.gap_estimated
    assert np.allclose(data.pace_grade_adjusted, data.pace, rtol=0.02)


def test_parse_fit_uphill_gap_is_faster():
    records = _flat_records(60)
    for i, record in enumerate(records):
        record["altitude"] = 100.0 + 0.15 * i
    data = parse_run_fit(build_fit(records))
    assert data.gap_estimated
    assert np.all(data.pace_grade_adjusted < data.pace)
    assert np.median(data.pace_grade_adjusted) < 0.85 * np.median(data.pace)


def test_parse_fit_downhill_gap_is_slower():
    records = _flat_records(60)
    for i, record in enumerate(records):
        record["altitude"] = 100.0 - 0.15 * i
    data = parse_run_fit(build_fit(records))
    assert np.all(data.pace_grade_adjusted > data.pace)


def test_parse_fit_without_elevation_has_no_gap():
    records = _flat_records(30)
    for record in records:
        record["altitude"] = None
    data = parse_run_fit(build_fit(records))
    assert data.pace_grade_adjusted is None
    assert not data.gap_estimated


def test_parse_fit_falls_back_to_distance_for_pace():
    records = _flat_records(30)
    for record in records:
        record["speed"] = None
    data = parse_run_fit(build_fit(records))
    assert np.allclose(data.pace, 60 / (3.0 * 3.6), rtol=0.01)


def test_parse_fit_drops_duplicate_timestamps():
    records = _flat_records(30)
    records.insert(5, dict(records[4]))
    data = parse_run_fit(build_fit(records))
    assert data.size == 30
    assert np.all(np.diff(data.time_min) > 0)


def test_parse_fit_rejects_unreadable_payload():
    payload = bytearray(build_fit(_flat_records(3)))
    payload[14:] = b"\x00" * len(payload[14:])
    with pytest.raises(ValueError, match="FIT"):
        parse_run_fit(bytes(payload))


def test_parse_run_file_dispatches_by_magic_bytes():
    fit_data = parse_run_file(build_fit(_flat_records(10)))
    assert fit_data.size == 10
    csv_data = parse_run_file(b"time,pace,hr\n0,5.5,50\n1,5.4,100\n")
    assert csv_data.size == 2


def test_fit_session_metadata():
    start = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
    records = _flat_records(30)
    for record in records:
        record["temperature"] = 20.0
    session = {
        "sport": 1,
        "sub_sport": 0,
        "start_time": start,
        "total_elapsed_time": 29.0,
        "total_timer_time": 29.0,
        "avg_heart_rate": 115,
        "max_heart_rate": 140,
    }
    data = parse_run_fit(build_fit(records, session=session))
    assert data.sport == "running"
    assert data.sub_sport == "generic"
    assert data.start_time == start
    assert data.elapsed_min == pytest.approx(29 / 60)
    assert data.timer_min == pytest.approx(29 / 60)
    assert data.pause_min == pytest.approx(0.0)
    assert data.max_gap_s == pytest.approx(1.0)
    assert data.avg_temp_c == pytest.approx(20.0)


def test_fit_pause_keep_and_compress():
    records = _flat_records(40)
    for record in records[20:]:
        record["timestamp"] += 600
    payload = build_fit(records)

    kept = parse_run_fit(payload)
    assert kept.duration_min == pytest.approx(639 / 60)
    assert kept.pause_min == pytest.approx(600 / 60)
    assert kept.timer_min == pytest.approx(39 / 60)
    assert kept.max_gap_s == pytest.approx(601.0)

    compressed = parse_run_file(payload, pause_policy="compress")
    assert compressed.duration_min == pytest.approx(39 / 60)
    assert compressed.pause_min == pytest.approx(600 / 60)
    assert compressed.timer_min == pytest.approx(39 / 60)
    assert compressed.max_gap_s == pytest.approx(601.0)


def test_fit_crc_check():
    payload = bytearray(build_fit(_flat_records(10)))
    payload[44] ^= 0x01
    with pytest.raises(ValueError, match="FIT"):
        parse_run_fit(bytes(payload), crc_check="raise")
    data = parse_run_fit(bytes(payload))
    assert data.size >= 2
    with pytest.raises(ValueError, match="crc_check"):
        parse_run_fit(bytes(payload), crc_check="nope")


def test_bundled_example_run_is_a_plain_csv():
    from importlib.resources import files

    text = (
        files("the_running_model")
        / "examples"
        / "interval_session.csv"
    ).read_text(encoding="utf-8")
    assert text.splitlines()[0] == "time,pace,hr"
    data = parse_run_csv(text.encode("utf-8"))
    assert 500 <= data.size <= 700
    assert data.duration_min == pytest.approx(50.3, abs=1.0)
    assert 3.0 < float(np.median(data.pace)) < 4.5
    assert data.hr.min() < 100
    assert data.hr.max() > 160
