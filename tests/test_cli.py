import csv
import io

import numpy as np
import pytest

from synthetic import run_to_fit_bytes, synthetic_run, synthetic_slow_run

from the_running_model.cli import CSV_COLUMNS, POOLED_COLUMNS, main


def _write_run(path, **params):
    times, paces, hr = synthetic_run(**params)
    path.write_bytes(run_to_fit_bytes(times, paces, hr))
    return path


def _read_csv(text):
    return list(csv.DictReader(io.StringIO(text)))


def test_fit_writes_csv_to_stdout(tmp_path, capsys):
    run = _write_run(tmp_path / "run.fit")
    code = main([str(run), "--format", "csv", "--quiet"])
    assert code == 0
    rows = _read_csv(capsys.readouterr().out)
    assert list(rows[0]) == list(CSV_COLUMNS)
    assert len(rows) == 1
    row = rows[0]
    assert row["file"] == str(run)
    assert row["model"] == "pace"
    assert row["status"] == "ok"
    assert int(row["n_points"]) == 301
    assert float(row["h_start"]) == pytest.approx(70.0)
    # The FIT encoding stores heart rate as whole bpm, so allow its rounding.
    assert float(row["h_rest"]) == pytest.approx(50.0, abs=1.0)
    assert float(row["k_linear"]) == pytest.approx(6.0, abs=0.4)
    assert float(row["tau"]) == pytest.approx(0.5, abs=0.05)
    assert float(row["beta"]) == 0.0
    assert float(row["rmse"]) < 1.0


def test_fixed_parameter_is_applied_and_reported(tmp_path, capsys):
    run = _write_run(tmp_path / "run.fit", beta=0.2)
    code = main(
        [
            str(run),
            "--model",
            "drift",
            "--fix",
            "h_rest=50",
            "--format",
            "csv",
            "--quiet",
        ]
    )
    assert code == 0
    row = _read_csv(capsys.readouterr().out)[0]
    assert row["fixed"] == "h_rest=50"
    assert float(row["h_rest"]) == 50.0
    assert float(row["k_linear"]) == pytest.approx(6.0, abs=0.2)
    assert float(row["beta"]) == pytest.approx(0.2, abs=0.02)


def test_fixed_tau_skips_the_search(tmp_path, capsys):
    run = _write_run(tmp_path / "run.fit")
    code = main(
        [
            str(run),
            "--fix",
            "tau=0.5",
            "--fix",
            "h_start=70",
            "--format",
            "csv",
            "--quiet",
        ]
    )
    assert code == 0
    row = _read_csv(capsys.readouterr().out)[0]
    assert row["fixed"] == "h_start=70 tau=0.5"
    assert float(row["tau"]) == 0.5
    assert float(row["h_start"]) == 70.0


def test_drift_with_fixed_zero_beta_matches_pace_model(tmp_path, capsys):
    run = _write_run(tmp_path / "run.fit")
    assert main([str(run), "--format", "csv", "--quiet"]) == 0
    pace_row = _read_csv(capsys.readouterr().out)[0]
    assert (
        main(
            [
                str(run),
                "--model",
                "drift",
                "--fix",
                "beta=0",
                "--format",
                "csv",
                "--quiet",
            ]
        )
        == 0
    )
    drift_row = _read_csv(capsys.readouterr().out)[0]
    for column in ("h_rest", "k_linear", "tau", "rmse"):
        assert drift_row[column] == pace_row[column]
    assert drift_row["fixed"] == "beta=0"


def test_directory_scan_is_flat_by_default(tmp_path, capsys):
    _write_run(tmp_path / "a.fit")
    nested = tmp_path / "nested"
    nested.mkdir()
    _write_run(nested / "b.fit")

    assert main([str(tmp_path), "--format", "csv", "--quiet"]) == 0
    rows = _read_csv(capsys.readouterr().out)
    assert [row["file"] for row in rows] == [str(tmp_path / "a.fit")]

    assert (
        main([str(tmp_path), "--recursive", "--format", "csv", "--quiet"])
        == 0
    )
    rows = _read_csv(capsys.readouterr().out)
    assert len(rows) == 2


def test_failed_file_becomes_an_error_row(tmp_path, capsys):
    good = _write_run(tmp_path / "good.fit")
    bad = tmp_path / "bad.fit"
    bad.write_bytes(b"definitely not a fit file")

    code = main([str(good), str(bad), "--format", "csv", "--quiet"])
    assert code == 1
    rows = _read_csv(capsys.readouterr().out)
    assert [row["status"] for row in rows] == ["ok", "error"]
    assert rows[1]["rmse"] == ""
    assert rows[1]["message"]


def test_strict_stops_at_the_first_failure(tmp_path, capsys):
    bad = tmp_path / "bad.fit"
    bad.write_bytes(b"definitely not a fit file")
    good = _write_run(tmp_path / "good.fit")

    code = main(
        [str(bad), str(good), "--strict", "--format", "csv", "--quiet"]
    )
    assert code == 1
    rows = _read_csv(capsys.readouterr().out)
    assert len(rows) == 1


def test_out_file_receives_csv(tmp_path, capsys):
    run = _write_run(tmp_path / "run.fit")
    out = tmp_path / "fits.csv"
    code = main([str(run), "--out", str(out), "--quiet"])
    assert code == 0
    assert capsys.readouterr().out == ""
    rows = _read_csv(out.read_text())
    assert rows[0]["status"] == "ok"


def test_table_format_shows_header(tmp_path, capsys):
    run = _write_run(tmp_path / "run.fit")
    assert main([str(run), "--format", "table", "--quiet"]) == 0
    text = capsys.readouterr().out
    assert "model: pace" in text
    assert "fixed: none" in text
    assert "h_rest" in text
    assert "run.fit" in text


def test_workers_preserve_file_order(tmp_path, capsys):
    first = _write_run(tmp_path / "a.fit")
    second = _write_run(tmp_path / "b.fit")
    code = main(
        [
            str(first),
            str(second),
            "--workers",
            "2",
            "--format",
            "csv",
            "--quiet",
        ]
    )
    assert code == 0
    rows = _read_csv(capsys.readouterr().out)
    assert [row["file"] for row in rows] == [str(first), str(second)]


def test_bad_fix_is_rejected(tmp_path):
    run = _write_run(tmp_path / "run.fit")
    assert main([str(run), "--fix", "h_rest=abc"]) == 2
    assert main([str(run), "--fix", "nope=1"]) == 2
    assert main([str(run), "--fix", "h_rest=500"]) == 2
    assert main([str(run), "--fix", "h_rest"]) == 2


def test_missing_path_is_rejected(tmp_path):
    assert main([str(tmp_path / "missing.fit")]) == 2


def test_pooled_fit_writes_one_row(tmp_path, capsys):
    first = _write_run(tmp_path / "a.fit", h_start=70, pace=4.5)
    second = _write_run(tmp_path / "b.fit", h_start=85, pace=5.5)
    code = main(
        [
            str(first),
            str(second),
            "--pooled",
            "--format",
            "csv",
            "--quiet",
        ]
    )
    assert code == 0
    rows = _read_csv(capsys.readouterr().out)
    assert len(rows) == 1
    row = rows[0]
    assert list(row) == list(POOLED_COLUMNS)
    assert row["scope"] == "pooled"
    assert row["n_files"] == "2"
    assert int(row["n_points"]) == 602
    assert float(row["h_rest"]) == pytest.approx(50.0, abs=1.0)
    assert float(row["k_linear"]) == pytest.approx(6.0, abs=0.4)
    assert row["status"] == "ok"


def test_pooled_fit_applies_fixed_parameters(tmp_path, capsys):
    first = _write_run(tmp_path / "a.fit", h_start=70, pace=4.5)
    second = _write_run(tmp_path / "b.fit", h_start=85, pace=5.5)
    code = main(
        [
            str(first),
            str(second),
            "--pooled",
            "--fix",
            "h_rest=50",
            "--format",
            "csv",
            "--quiet",
        ]
    )
    assert code == 0
    row = _read_csv(capsys.readouterr().out)[0]
    assert row["fixed"] == "h_rest=50"
    assert float(row["h_rest"]) == 50.0


def test_pooled_per_run_output(tmp_path, capsys):
    first = _write_run(tmp_path / "a.fit", h_start=70, pace=4.5)
    second = _write_run(tmp_path / "b.fit", h_start=85, pace=5.5)
    out = tmp_path / "per_run.csv"
    code = main(
        [
            str(first),
            str(second),
            "--pooled",
            "--per-run-out",
            str(out),
            "--format",
            "csv",
            "--quiet",
        ]
    )
    assert code == 0
    pooled_row = _read_csv(capsys.readouterr().out)[0]
    rows = _read_csv(out.read_text())
    assert [row["file"] for row in rows] == [str(first), str(second)]
    assert all(row["status"] == "ok" for row in rows)
    for row in rows:
        names = {item.split("=")[0] for item in row["fixed"].split()}
        assert names == {"h_rest", "k_linear", "tau"}
        assert float(row["h_rest"]) == pytest.approx(
            float(pooled_row["h_rest"])
        )
    # The shared parameters should fit a noise-free run almost exactly.
    assert max(float(row["rmse"]) for row in rows) < 0.5


def test_pooled_fit_reports_skipped_files(tmp_path, capsys):
    good = _write_run(tmp_path / "good.fit")
    bad = tmp_path / "bad.fit"
    bad.write_bytes(b"definitely not a fit file")
    code = main(
        [str(bad), str(good), "--pooled", "--format", "csv", "--quiet"]
    )
    assert code == 1
    row = _read_csv(capsys.readouterr().out)[0]
    assert row["status"] == "partial"
    assert row["n_files"] == "1"
    assert "skipped" in row["message"]


def test_pooled_fit_table(tmp_path, capsys):
    run = _write_run(tmp_path / "run.fit")
    assert (
        main([str(run), "--pooled", "--format", "table", "--quiet"]) == 0
    )
    text = capsys.readouterr().out
    assert "model: pace" in text
    assert "files" in text
    assert "h_rest" in text


def test_per_run_out_requires_pooled(tmp_path):
    run = _write_run(tmp_path / "run.fit")
    code = main([str(run), "--per-run-out", str(tmp_path / "x.csv")])
    assert code == 2


def test_pooled_strict_stops_on_bad_file(tmp_path, capsys):
    good = _write_run(tmp_path / "good.fit")
    bad = tmp_path / "bad.fit"
    bad.write_bytes(b"definitely not a fit file")
    code = main(
        [
            str(bad),
            str(good),
            "--pooled",
            "--strict",
            "--format",
            "csv",
            "--quiet",
        ]
    )
    assert code == 1
    assert capsys.readouterr().out == ""


def _write_slow_run(path, **params):
    times, paces, hr = synthetic_slow_run(**params)
    path.write_bytes(run_to_fit_bytes(times, paces, hr))
    return path


def test_slow_model_fit(tmp_path, capsys):
    run = _write_slow_run(
        tmp_path / "slow.fit", b_slope=0.2, tau_d=20.0, v0=9.0
    )
    code = main(
        [
            str(run),
            "--model",
            "slow",
            "--tau-d",
            "20",
            "--v0",
            "9",
            "--format",
            "csv",
            "--quiet",
        ]
    )
    assert code == 0
    row = _read_csv(capsys.readouterr().out)[0]
    assert row["model"] == "slow"
    assert row["status"] == "ok"
    assert float(row["b_slope"]) == pytest.approx(0.2, abs=0.03)
    assert float(row["h_rest"]) == pytest.approx(50.0, abs=1.5)


def test_slow_fixed_parameter_is_reported(tmp_path, capsys):
    run = _write_slow_run(
        tmp_path / "slow.fit", b_slope=0.2, tau_d=20.0, v0=9.0
    )
    code = main(
        [
            str(run),
            "--model",
            "slow",
            "--tau-d",
            "20",
            "--fix",
            "b_slope=0.2",
            "--format",
            "csv",
            "--quiet",
        ]
    )
    assert code == 0
    row = _read_csv(capsys.readouterr().out)[0]
    assert row["fixed"] == "b_slope=0.2"
    assert float(row["b_slope"]) == 0.2


def test_slow_model_validates_fixes_and_options(tmp_path):
    run = _write_slow_run(tmp_path / "slow.fit")
    assert main([str(run), "--model", "slow", "--fix", "beta=0"]) == 2
    assert main([str(run), "--fix", "b_slope=0.1"]) == 2
    assert main([str(run), "--model", "slow", "--tau-d", "0"]) == 2
    assert main([str(run), "--model", "slow", "--v0", "-1"]) == 2


def test_slow_table_shows_slope_column(tmp_path, capsys):
    run = _write_slow_run(tmp_path / "slow.fit")
    code = main(
        [str(run), "--model", "slow", "--format", "table", "--quiet"]
    )
    assert code == 0
    text = capsys.readouterr().out
    assert "b_slope" in text
    assert "model: slow" in text


def test_pooled_slow_fit(tmp_path, capsys):
    first = _write_slow_run(tmp_path / "a.fit", h_start=70, pace=4.5)
    second = _write_slow_run(tmp_path / "b.fit", h_start=85, pace=5.5)
    code = main(
        [
            str(first),
            str(second),
            "--pooled",
            "--model",
            "slow",
            "--tau-d",
            "20",
            "--v0",
            "9",
            "--format",
            "csv",
            "--quiet",
        ]
    )
    assert code == 0
    row = _read_csv(capsys.readouterr().out)[0]
    assert row["scope"] == "pooled"
    assert float(row["b_slope"]) == pytest.approx(0.2, abs=0.03)


def test_csv_reports_excess_beat_units(tmp_path, capsys):
    run = _write_run(tmp_path / "run.fit")
    assert main([str(run), "--format", "csv", "--quiet"]) == 0
    row = _read_csv(capsys.readouterr().out)[0]
    k = float(row["k_linear"])
    assert float(row["m_per_excess_beat"]) == pytest.approx(
        1000.0 / (60.0 * k), rel=0.01
    )
    assert float(row["excess_beats_per_km"]) == pytest.approx(
        60.0 * k, abs=0.1
    )


def test_h_rest_file_anchors_each_run(tmp_path, capsys):
    run = _write_run(tmp_path / "run.fit", h_rest=60.0, k_linear=5.0)
    mapping = tmp_path / "rest.csv"
    mapping.write_text("file,h_rest\nrun.fit,60\n")
    code = main(
        [
            str(run),
            "--h-rest-file",
            str(mapping),
            "--format",
            "csv",
            "--quiet",
        ]
    )
    assert code == 0
    row = _read_csv(capsys.readouterr().out)[0]
    assert row["fixed"] == "h_rest=60"
    assert float(row["h_rest"]) == 60.0
    assert float(row["k_linear"]) == pytest.approx(5.0, abs=0.3)
    assert float(row["rmse"]) < 0.5


def test_h_rest_file_validation(tmp_path):
    run = _write_run(tmp_path / "run.fit")
    bad = tmp_path / "bad.csv"
    bad.write_text("file,value\nrun.fit,60\n")
    assert main([str(run), "--h-rest-file", str(bad)]) == 2
    missing = tmp_path / "missing.csv"
    assert main([str(run), "--h-rest-file", str(missing)]) == 2
    good = tmp_path / "good.csv"
    good.write_text("file,h_rest\nrun.fit,60\n")
    assert (
        main(
            [
                str(run),
                "--pooled",
                "--h-rest-file",
                str(good),
            ]
        )
        == 2
    )


def test_hr_ceiling_can_exclude_every_sample(tmp_path, capsys):
    run = _write_run(tmp_path / "run.fit")
    code = main(
        [
            str(run),
            "--h-max",
            "60",
            "--format",
            "csv",
            "--quiet",
        ]
    )
    assert code == 1
    row = _read_csv(capsys.readouterr().out)[0]
    assert row["status"] == "error"
    assert "valid samples" in row["message"]


def test_hr_ceiling_options_are_validated(tmp_path):
    run = _write_run(tmp_path / "run.fit")
    assert main([str(run), "--h-max", "0"]) == 2
    assert main([str(run), "--max-hr-fraction", "0"]) == 2
    assert main([str(run), "--max-hr-fraction", "1.2"]) == 2


def test_table_shows_excess_beat_column(tmp_path, capsys):
    run = _write_run(tmp_path / "run.fit")
    assert main([str(run), "--format", "table", "--quiet"]) == 0
    assert "m/beat" in capsys.readouterr().out


def _write_session_run(path, **params):
    from datetime import datetime, timezone

    times, paces, hr = synthetic_run(**params)
    session = {
        "sport": 1,
        "sub_sport": 0,
        "start_time": datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc),
        "total_elapsed_time": float(times[-1] * 60.0),
        "total_timer_time": float(times[-1] * 60.0),
        "avg_heart_rate": int(hr.mean()),
        "max_heart_rate": int(hr.max()),
    }
    path.write_bytes(
        run_to_fit_bytes(
            times, paces, hr, session=session, temperature=18.0
        )
    )
    return path


def test_fit_csv_carries_session_metadata(tmp_path, capsys):
    run = _write_session_run(tmp_path / "12345678-run.fit")
    assert main([str(run), "--format", "csv", "--quiet"]) == 0
    row = _read_csv(capsys.readouterr().out)[0]
    assert row["filename"] == "12345678-run.fit"
    assert row["activity_id"] == "12345678"
    assert len(row["sha256"]) == 64
    assert row["date"] == "2026-12-01"
    assert row["start_time"].startswith("2026-12-01T10:00")
    assert row["sport"] == "running"
    assert row["sub_sport"] == "generic"
    assert float(row["temp_c"]) == 18.0
    assert float(row["pause_min"]) == 0.0


def test_fit_csv_gap_and_pause_policy(tmp_path, capsys):
    times = np.concatenate(
        (np.linspace(0.0, 10.0, 101), np.linspace(20.0, 30.0, 101))
    )
    paces = np.full_like(times, 5.0)
    hr = np.full_like(times, 120.0)
    run = tmp_path / "pause.fit"
    run.write_bytes(run_to_fit_bytes(times, paces, hr))
    keep = main([str(run), "--format", "csv", "--quiet"])
    assert keep == 0
    row = _read_csv(capsys.readouterr().out)[0]
    assert float(row["duration_min"]) == pytest.approx(30.0)
    assert float(row["pause_min"]) == pytest.approx(9.9, abs=0.2)
    assert float(row["max_gap_s"]) == pytest.approx(600.0, abs=1.0)

    compressed = main(
        [
            str(run),
            "--pause-policy",
            "compress",
            "--format",
            "csv",
            "--quiet",
        ]
    )
    assert compressed == 0
    row = _read_csv(capsys.readouterr().out)[0]
    assert float(row["duration_min"]) == pytest.approx(20.1, abs=0.2)
    assert float(row["pause_min"]) == pytest.approx(9.9, abs=0.2)


def test_dedupe_marks_duplicate_content(tmp_path, capsys):
    first = _write_run(tmp_path / "11111111-a.fit")
    second = tmp_path / "22222222-b.fit"
    second.write_bytes(first.read_bytes())
    assert (
        main(
            [
                str(first),
                str(second),
                "--dedupe",
                "--format",
                "csv",
                "--quiet",
            ]
        )
        == 0
    )
    rows = _read_csv(capsys.readouterr().out)
    assert [row["status"] for row in rows] == ["ok", "duplicate"]
    assert rows[0]["sha256"] == rows[1]["sha256"]
    assert rows[1]["duplicate_of"] == str(first)

    assert (
        main([str(first), str(second), "--format", "csv", "--quiet"]) == 0
    )
    rows = _read_csv(capsys.readouterr().out)
    assert [row["status"] for row in rows] == ["ok", "ok"]
    assert rows[1]["duplicate_of"] == str(first)


def test_metadata_file_sets_per_run_h_max(tmp_path, capsys):
    run = _write_run(
        tmp_path / "run.fit",
        h_rest=70.0,
        k_linear=6.0,
        pace=4.0,
        swing=0.2,
        duration=40.0,
    )
    metadata = tmp_path / "meta.csv"
    metadata.write_text("file,h_rest,h_max\nrun.fit,100,140\n")
    code = main(
        [
            str(run),
            "--metadata-file",
            str(metadata),
            "--format",
            "csv",
            "--quiet",
        ]
    )
    assert code == 0
    row = _read_csv(capsys.readouterr().out)[0]
    assert row["fixed"] == "h_rest=100"
    assert float(row["h_rest"]) == 100.0
    assert float(row["h_max"]) == 140.0

    pooled = main(
        [
            str(run),
            "--pooled",
            "--metadata-file",
            str(metadata),
        ]
    )
    assert pooled == 2  # per-run h_rest is not supported with --pooled

    hmax_only = tmp_path / "hmax.csv"
    hmax_only.write_text("file,h_max\nrun.fit,140\n")
    assert (
        main(
            [
                str(run),
                "--pooled",
                "--metadata-file",
                str(hmax_only),
            ]
        )
        == 0
    )


def test_crc_check_reports_bad_crc(tmp_path, capsys):
    run = _write_run(tmp_path / "crc.fit")
    payload = bytearray(run.read_bytes())
    payload[52] ^= 0x01  # temperature byte of the first record
    run.write_bytes(bytes(payload))
    assert main([str(run), "--format", "csv", "--quiet"]) == 0
    assert _read_csv(capsys.readouterr().out)[0]["status"] == "ok"
    assert (
        main(
            [
                str(run),
                "--crc-check",
                "raise",
                "--format",
                "csv",
                "--quiet",
            ]
        )
        == 1
    )
    row = _read_csv(capsys.readouterr().out)[0]
    assert row["status"] == "error"
    assert "FIT" in row["message"]


def test_metadata_file_conflicts_with_h_rest_file(tmp_path):
    run = _write_run(tmp_path / "run.fit")
    metadata = tmp_path / "meta.csv"
    metadata.write_text("file,h_rest\nrun.fit,50\n")
    code = main(
        [
            str(run),
            "--metadata-file",
            str(metadata),
            "--h-rest-file",
            str(metadata),
        ]
    )
    assert code == 2


def test_activity_id_uses_the_activity_number(tmp_path, capsys):
    run = _write_run(tmp_path / "30285-18667256.fit")
    assert main([str(run), "--format", "csv", "--quiet"]) == 0
    row = _read_csv(capsys.readouterr().out)[0]
    assert row["activity_id"] == "18667256"
