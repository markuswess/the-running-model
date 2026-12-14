"""Batch fitting of real runs from the command line."""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .data import parse_run_file
from .fitting import (
    PARAM_BOUNDS,
    TAU_D_RANGE,
    V0_RANGE,
    fit_hr_model,
    fit_hr_model_pooled,
)
from .units import (
    k_to_excess_beats_per_km,
    k_to_metres_per_excess_beat,
)

CSV_COLUMNS = (
    "file",
    "filename",
    "activity_id",
    "sha256",
    "duplicate_of",
    "date",
    "start_time",
    "sport",
    "sub_sport",
    "model",
    "n_points",
    "duration_min",
    "elapsed_min",
    "timer_min",
    "pause_min",
    "max_gap_s",
    "temp_c",
    "distance_km",
    "h_start",
    "h_rest",
    "h_max",
    "k_linear",
    "tau",
    "beta",
    "b_slope",
    "m_per_excess_beat",
    "excess_beats_per_km",
    "rmse",
    "mae",
    "bias",
    "fixed",
    "status",
    "message",
)

TABLE_COLUMNS = (
    ("file", "file"),
    ("date", "date"),
    ("n", "n_points"),
    ("dur", "duration_min"),
    ("km", "distance_km"),
    ("h_start", "h_start"),
    ("h_rest", "h_rest"),
    ("k", "k_linear"),
    ("m/beat", "m_per_excess_beat"),
    ("tau", "tau"),
    ("drift", "beta"),
    ("rmse", "rmse"),
    ("status", "status"),
    ("bound", "bound"),
)


def _table_columns(model):
    return tuple(
        ("b_slope", "b_slope")
        if column == "beta" and model == "slow"
        else (label, column)
        for label, column in TABLE_COLUMNS
    )


POOLED_COLUMNS = (
    "scope",
    "n_files",
    "date_start",
    "date_end",
    "n_points",
    "duration_min",
    "distance_km",
    "h_rest",
    "k_linear",
    "tau",
    "beta",
    "b_slope",
    "m_per_excess_beat",
    "excess_beats_per_km",
    "rmse",
    "mae",
    "bias",
    "fixed",
    "status",
    "message",
)

POOLED_TABLE_COLUMNS = (
    ("files", "n_files"),
    ("from", "date_start"),
    ("to", "date_end"),
    ("n", "n_points"),
    ("dur", "duration_min"),
    ("km", "distance_km"),
    ("h_rest", "h_rest"),
    ("k", "k_linear"),
    ("m/beat", "m_per_excess_beat"),
    ("tau", "tau"),
    ("drift", "beta"),
    ("rmse", "rmse"),
    ("status", "status"),
    ("bound", "bound"),
)


def _pooled_table_columns(model):
    return tuple(
        ("b_slope", "b_slope")
        if column == "beta" and model == "slow"
        else (label, column)
        for label, column in POOLED_TABLE_COLUMNS
    )


FIXABLE = (*PARAM_BOUNDS, "h_start")


def main(argv=None):
    """Entry point for ``the-running-model fit``."""
    args = _build_parser().parse_args(argv)
    try:
        fixed = _parse_fixes(args.fix, args.model)
        files = _collect_paths(args.paths, args.recursive)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if not files:
        print("error: no FIT files found", file=sys.stderr)
        return 2
    if args.h_max <= 0:
        print("error: --h-max must be positive", file=sys.stderr)
        return 2
    if not 0.0 < args.max_hr_fraction <= 1.0:
        print("error: --max-hr-fraction must be in (0, 1]", file=sys.stderr)
        return 2
    if args.max_points < 3:
        print("error: --max-points must be at least 3", file=sys.stderr)
        return 2
    if args.max_gap_s <= 0:
        print("error: --max-gap-s must be positive", file=sys.stderr)
        return 2
    if not TAU_D_RANGE[0] <= args.tau_d <= TAU_D_RANGE[1]:
        print(
            f"error: --tau-d must be between {TAU_D_RANGE[0]:g} and "
            f"{TAU_D_RANGE[1]:g} min",
            file=sys.stderr,
        )
        return 2
    if not V0_RANGE[0] <= args.v0 <= V0_RANGE[1]:
        print(
            f"error: --v0 must be between {V0_RANGE[0]:g} and "
            f"{V0_RANGE[1]:g} km/h",
            file=sys.stderr,
        )
        return 2
    if args.per_run_out and not args.pooled:
        print("error: --per-run-out requires --pooled", file=sys.stderr)
        return 2
    if args.metadata_file and args.h_rest_file:
        print(
            "error: use --metadata-file or --h-rest-file, not both",
            file=sys.stderr,
        )
        return 2

    metadata = {}
    metadata_path = args.metadata_file or args.h_rest_file
    if metadata_path:
        try:
            metadata = _read_metadata_file(metadata_path)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    if args.pooled and any(
        entry["h_rest"] is not None for entry in metadata.values()
    ):
        print(
            "error: per-run h_rest is not supported with --pooled",
            file=sys.stderr,
        )
        return 2

    hashes, duplicate_of = _hash_files(files)

    if args.pooled:
        return _run_pooled(
            args, fixed, files, metadata, hashes, duplicate_of
        )

    if args.strict and args.workers > 1:
        print(
            "note: --strict runs sequentially; ignoring --workers",
            file=sys.stderr,
        )
        args.workers = 1

    jobs = [
        _job(
            args,
            path,
            fixed,
            metadata,
            hashes.get(str(path), ""),
            duplicate_of.get(str(path)),
        )
        for path in files
    ]
    rows = []
    try:
        for index, row in enumerate(_run_jobs(jobs, args.workers), 1):
            rows.append(row)
            if not args.quiet:
                print(
                    f"[{index}/{len(jobs)}] {Path(row['file']).name}: "
                    f"{row['status']}",
                    file=sys.stderr,
                )
            if args.strict and row["status"] not in ("ok", "duplicate"):
                break
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130

    errors = sum(row["status"] == "error" for row in rows)
    ok = sum(row["status"] == "ok" for row in rows)
    duplicates = sum(row["status"] == "duplicate" for row in rows)
    _write_rows(rows, CSV_COLUMNS, _table_columns(args.model), args, fixed)
    if not args.quiet:
        print(
            f"{ok} fitted, {errors} failed, {duplicates} duplicates",
            file=sys.stderr,
        )
    return 1 if errors else 0


def _job(args, path, fixed, metadata, digest, duplicate):
    entry = metadata.get(Path(path).name, {})
    return {
        "path": str(path),
        "model": args.model,
        "fixed": fixed,
        "use_gap": args.gap,
        "max_points": args.max_points,
        "tau_d": args.tau_d,
        "v0": args.v0,
        "h_max": args.h_max,
        "max_hr_fraction": args.max_hr_fraction,
        "h_rest": entry.get("h_rest"),
        "h_max_override": entry.get("h_max"),
        "sha256": digest,
        "duplicate_of": duplicate,
        "dedupe": args.dedupe,
        "pause_policy": args.pause_policy,
        "max_gap_s": args.max_gap_s,
        "crc_check": args.crc_check,
    }


def _run_pooled(args, fixed, files, metadata, hashes, duplicate_of):
    """Fit one shared parameter set to all runs."""
    if args.workers > 1 and not args.quiet:
        print(
            "note: --workers does not apply to pooled fits",
            file=sys.stderr,
        )

    used = []
    failures = []
    duplicates = 0
    for index, path in enumerate(files, 1):
        duplicate = duplicate_of.get(str(path))
        if args.dedupe and duplicate:
            duplicates += 1
            continue
        try:
            data = _load_run(
                path,
                args.gap,
                args.pause_policy,
                args.crc_check,
                args.max_gap_s,
            )
        except (OSError, ValueError) as exc:
            failures.append(path)
            print(f"{Path(path).name}: {exc}", file=sys.stderr)
            if args.strict:
                return 1
            continue
        entry = metadata.get(Path(path).name, {})
        h_start = fixed.get("h_start", float(data.hr[0]))
        h_max = (
            entry["h_max"]
            if entry.get("h_max") is not None
            else args.h_max
        )
        used.append(
            {
                "path": str(path),
                "data": data,
                "h_start": h_start,
                "h_max": h_max,
                "sha256": hashes.get(str(path), ""),
                "duplicate_of": duplicate,
            }
        )
        if not args.quiet:
            print(
                f"[{index}/{len(files)}] {Path(path).name}: ok",
                file=sys.stderr,
            )

    if not used:
        print("error: no run could be read", file=sys.stderr)
        return 1

    params = {
        key: value for key, value in fixed.items() if key != "h_start"
    }
    try:
        result = fit_hr_model_pooled(
            [
                (
                    entry["data"].time_min,
                    entry["data"].pace_for(args.gap),
                    entry["data"].hr,
                    entry["h_start"],
                )
                for entry in used
            ],
            model=args.model,
            tau_d=args.tau_d,
            v0=args.v0,
            h_max=args.h_max,
            max_hr_fraction=args.max_hr_fraction,
            h_max_per_run=[entry["h_max"] for entry in used],
            fixed=params,
            max_points=args.max_points,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    hits = _bound_hits(result, args.model, params)
    message = result.message
    if hits:
        message = f"{message}; at bound: {', '.join(hits)}"
    if failures:
        message = f"{message}; {len(failures)} file(s) skipped"
    if duplicates:
        message = f"{message}; {duplicates} duplicate(s) skipped"

    distances = [
        entry["data"].total_km
        for entry in used
        if entry["data"].total_km
    ]
    start_dates = [
        entry["data"].start_time.date().isoformat()
        for entry in used
        if entry["data"].start_time
    ]
    row = {column: "" for column in POOLED_COLUMNS}
    row.update(
        scope="pooled",
        n_files=len(used),
        date_start=min(start_dates) if start_dates else "",
        date_end=max(start_dates) if start_dates else "",
        n_points=sum(entry["data"].size for entry in used),
        duration_min=sum(
            entry["data"].duration_min for entry in used
        ),
        distance_km=sum(distances) if distances else None,
        h_rest=result.h_rest,
        k_linear=result.k_linear,
        tau=result.tau,
        beta=result.beta,
        b_slope=result.b_slope,
        m_per_excess_beat=_metres_per_beat(result.k_linear),
        excess_beats_per_km=_excess_beats(result.k_linear),
        rmse=result.rmse,
        mae=result.mae,
        bias=result.bias,
        fixed=_format_fixed(sorted(fixed), fixed),
        status="partial" if failures else "ok",
        message=message,
        bound=", ".join(hits),
    )
    _write_rows(
        [row],
        POOLED_COLUMNS,
        _pooled_table_columns(args.model),
        args,
        fixed,
    )

    if args.per_run_out:
        if not _write_per_run(args, result, used):
            return 1

    if not args.quiet:
        print(
            f"pooled {len(used)} of {len(files)} runs",
            file=sys.stderr,
        )
    return 1 if failures else 0


def _write_per_run(args, result, used):
    """Write per-run errors using the pooled parameters."""
    pooled = {
        "h_rest": result.h_rest,
        "k_linear": result.k_linear,
        "tau": result.tau,
    }
    if args.model == "drift":
        pooled["beta"] = result.beta
    if args.model == "slow":
        pooled["b_slope"] = result.b_slope
    rows = []
    for entry in used:
        data = entry["data"]
        row = {column: "" for column in CSV_COLUMNS}
        row.update(
            file=entry["path"],
            filename=Path(entry["path"]).name,
            activity_id=_activity_id(entry["path"]),
            duplicate_of=entry.get("duplicate_of") or "",
            model=args.model,
            bound="",
        )
        try:
            run_result = fit_hr_model(
                data.time_min,
                data.pace_for(args.gap),
                data.hr,
                h_start=entry["h_start"],
                h_rest=pooled["h_rest"],
                k_linear=pooled["k_linear"],
                tau=pooled["tau"],
                beta=pooled.get("beta", 0.0),
                b_slope=pooled.get("b_slope", 0.1),
                model=args.model,
                tau_d=args.tau_d,
                v0=args.v0,
                h_max=entry["h_max"],
                max_hr_fraction=args.max_hr_fraction,
                fixed=pooled,
                max_points=args.max_points,
            )
        except ValueError as exc:
            rows.append(_fail(row, str(exc)))
            continue
        rows.append(
            _row_from_result(
                row,
                entry["path"],
                args.model,
                data,
                entry["h_start"],
                run_result,
                pooled,
                [],
                entry["h_max"],
                entry.get("sha256", ""),
                entry.get("duplicate_of"),
            )
        )
    try:
        with open(args.per_run_out, "w", newline="") as stream:
            _write_csv(rows, stream, CSV_COLUMNS)
    except OSError as exc:
        print(
            f"error: could not write {args.per_run_out}: {exc}",
            file=sys.stderr,
        )
        return False
    return True


def _build_parser():
    parser = argparse.ArgumentParser(
        prog="the-running-model fit",
        description=(
            "Fit the heart-rate model to real runs (FIT files or CSV exports)."
        ),
    )
    parser.add_argument(
        "paths",
        nargs="+",
        metavar="PATH",
        help="run files, or directories searched for .fit files",
    )
    parser.add_argument(
        "--model",
        choices=("pace", "drift", "slow"),
        default="pace",
        help=(
            "pace fits H_rest, k_linear and tau; drift also fits beta; "
            "slow fits b_slope with --tau-d and --v0 fixed (default: pace)"
        ),
    )
    parser.add_argument(
        "--fix",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help=(
            "hold a parameter fixed; repeatable, e.g. --fix h_rest=50. "
            "Names: " + ", ".join(FIXABLE)
        ),
    )
    parser.add_argument(
        "--gap",
        action="store_true",
        help="use the estimated grade-adjusted pace when available",
    )
    parser.add_argument(
        "--tau-d",
        type=float,
        default=30.0,
        metavar="MIN",
        help="slow model: drift time constant in minutes (default: 30)",
    )
    parser.add_argument(
        "--v0",
        type=float,
        default=10.0,
        metavar="KMH",
        help="slow model: drift pace threshold in km/h (default: 10)",
    )
    parser.add_argument(
        "--h-max",
        type=float,
        default=190.0,
        metavar="BPM",
        help=(
            "maximal heart rate: fit ceiling and asymptote cap "
            "(default: 190)"
        ),
    )
    parser.add_argument(
        "--max-hr-fraction",
        type=float,
        default=0.92,
        metavar="F",
        help="fit only samples below F*h_max (default: 0.92)",
    )
    parser.add_argument(
        "--metadata-file",
        metavar="FILE",
        help=(
            "CSV with per-run anchors (columns: file,h_rest,h_max; "
            "h_rest optional for pooled fits)"
        ),
    )
    parser.add_argument(
        "--h-rest-file",
        metavar="FILE",
        help="alias for --metadata-file with a file,h_rest table",
    )
    parser.add_argument(
        "--pause-policy",
        choices=("keep", "compress"),
        default="keep",
        help=(
            "FIT pauses: keep elapsed time, or compress recording gaps "
            "above --max-gap-s (default: keep)"
        ),
    )
    parser.add_argument(
        "--max-gap-s",
        type=float,
        default=5.0,
        metavar="S",
        help="FIT gap threshold for pause detection (default: 5)",
    )
    parser.add_argument(
        "--crc-check",
        choices=("disabled", "warn", "raise"),
        default="disabled",
        help="FIT CRC policy (default: disabled)",
    )
    parser.add_argument(
        "--dedupe",
        action="store_true",
        help="skip files whose SHA-256 matches an earlier file",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="search directories recursively",
    )
    parser.add_argument(
        "--pooled",
        action="store_true",
        help=(
            "fit one shared parameter set to all runs instead of one fit "
            "per run; pooled metrics cover all samples"
        ),
    )
    parser.add_argument(
        "--per-run-out",
        metavar="FILE",
        help=(
            "with --pooled, write each run's error under the shared "
            "parameters to FILE"
        ),
    )
    parser.add_argument(
        "--max-points",
        type=int,
        default=800,
        help="subsample size used by the fit (default: 800)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="parallel processes for per-run fits (default: 1)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="stop at the first failed file",
    )
    parser.add_argument(
        "--format",
        choices=("auto", "table", "csv"),
        default="auto",
        help="output format; auto is CSV when piped or written to --out",
    )
    parser.add_argument(
        "--out",
        metavar="FILE",
        help="write the results to FILE instead of stdout",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="do not print progress to stderr",
    )
    return parser


def _parse_fixes(items, model="pace"):
    allowed = {"h_start", "h_rest", "k_linear", "tau"}
    if model in ("pace", "drift"):
        allowed.add("beta")
    if model == "slow":
        allowed.add("b_slope")
    fixed = {}
    for item in items:
        name, separator, value = item.partition("=")
        name = name.strip()
        if not separator or not name:
            raise ValueError(f"--fix expects NAME=VALUE, got {item!r}")
        if name not in allowed:
            raise ValueError(
                f"parameter {name!r} is not part of the {model} model; "
                f"choose from {', '.join(sorted(allowed))}"
            )
        if name in fixed:
            raise ValueError(f"--fix {name} given more than once")
        try:
            fixed[name] = float(value)
        except ValueError as exc:
            raise ValueError(
                f"--fix {name}: {value!r} is not a number"
            ) from exc
    for name, value in fixed.items():
        if name == "h_start":
            if not 0.0 < value < 250.0:
                raise ValueError("--fix h_start must be between 0 and 250 bpm")
            continue
        lower, upper = PARAM_BOUNDS[name]
        if not lower <= value <= upper:
            raise ValueError(
                f"--fix {name}={value:g} is outside [{lower:g}, {upper:g}]"
            )
    return fixed


def _collect_paths(inputs, recursive):
    candidates = []
    missing = []
    for item in inputs:
        path = Path(item).expanduser()
        if path.is_dir():
            pattern = "**/*" if recursive else "*"
            for candidate in sorted(path.glob(pattern)):
                if candidate.is_file() and candidate.suffix.lower() == ".fit":
                    candidates.append(candidate)
        elif path.exists():
            candidates.append(path)
        else:
            missing.append(item)
    if missing:
        raise ValueError("no such file or directory: " + ", ".join(missing))

    files = []
    seen = set()
    for path in candidates:
        key = path.resolve()
        if key not in seen:
            seen.add(key)
            files.append(path)
    return files


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _hash_files(files):
    hashes = {}
    duplicate_of = {}
    first = {}
    for path in files:
        key = str(path)
        try:
            digest = _sha256(path)
        except OSError:
            digest = ""
        hashes[key] = digest
        if digest:
            if digest in first:
                duplicate_of[key] = first[digest]
            else:
                first[digest] = key
    return hashes, duplicate_of


def _activity_id(path):
    groups = re.findall(r"\d+", Path(path).name)
    candidates = [group for group in groups if len(group) >= 6]
    if candidates:
        return candidates[-1]
    return groups[-1] if groups else ""


def _read_metadata_file(path):
    entries = {}
    try:
        with open(path, newline="") as stream:
            reader = csv.DictReader(stream)
            names = {
                (field or "").strip().lower(): field
                for field in (reader.fieldnames or [])
            }
            file_field = names.get("file")
            rest_field = names.get("h_rest")
            max_field = names.get("h_max")
            if file_field is None or (
                rest_field is None and max_field is None
            ):
                raise ValueError(
                    f"{path}: expected columns file,h_rest[,h_max]"
                )
            for line_no, row in enumerate(reader, start=2):
                name = (row.get(file_field) or "").strip()
                if not name:
                    raise ValueError(f"{path}:{line_no}: missing file name")
                rest = _optional_float(row.get(rest_field), path, line_no)
                h_max = _optional_float(row.get(max_field), path, line_no)
                if rest is None and h_max is None:
                    raise ValueError(
                        f"{path}:{line_no}: h_rest or h_max required"
                    )
                if rest is not None and not 0.0 < rest < 250.0:
                    raise ValueError(
                        f"{path}:{line_no}: h_rest must be in (0, 250)"
                    )
                if h_max is not None and not 0.0 < h_max < 250.0:
                    raise ValueError(
                        f"{path}:{line_no}: h_max must be in (0, 250)"
                    )
                key = Path(name).name
                if key in entries:
                    raise ValueError(
                        f"{path}:{line_no}: duplicate entry for {name}"
                    )
                entries[key] = {"h_rest": rest, "h_max": h_max}
    except OSError as exc:
        raise ValueError(f"could not read {path}: {exc}") from exc
    return entries


def _optional_float(raw, path, line_no):
    if raw is None or not str(raw).strip():
        return None
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(
            f"{path}:{line_no}: expected a number, got {raw!r}"
        ) from exc


def _run_jobs(jobs, workers):
    if workers <= 1:
        for job in jobs:
            yield _fit_job(job)
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        yield from pool.map(_fit_job, jobs)


def _load_run(path, use_gap, pause_policy, crc_check, max_gap_s):
    data = parse_run_file(
        Path(path).read_bytes(),
        source=Path(path).name,
        pause_policy=pause_policy,
        max_gap_s=max_gap_s,
        crc_check=crc_check,
    )
    if use_gap and data.pace_grade_adjusted is None:
        print(
            f"{Path(path).name}: no elevation data, using recorded pace",
            file=sys.stderr,
        )
    return data


def _fit_job(job):
    """Fit one file and return a CSV-style row.  Runs in worker processes."""
    path = job["path"]
    model = job["model"]
    row = {column: "" for column in CSV_COLUMNS}
    row.update(
        file=path,
        filename=Path(path).name,
        activity_id=_activity_id(path),
        sha256=job.get("sha256") or "",
        duplicate_of=job.get("duplicate_of") or "",
    )
    if job["dedupe"] and job.get("duplicate_of"):
        row.update(
            status="duplicate",
            message=f"duplicate of {job['duplicate_of']}",
        )
        return row

    try:
        data = _load_run(
            path,
            job["use_gap"],
            job["pause_policy"],
            job["crc_check"],
            job["max_gap_s"],
        )
    except (OSError, ValueError) as exc:
        return _fail(row, str(exc))

    params = {
        key: value for key, value in job["fixed"].items() if key != "h_start"
    }
    if job["h_rest"] is not None:
        params["h_rest"] = job["h_rest"]
    h_max = (
        job["h_max_override"]
        if job["h_max_override"] is not None
        else job["h_max"]
    )
    h_start = job["fixed"].get("h_start", float(data.hr[0]))
    try:
        result = fit_hr_model(
            data.time_min,
            data.pace_for(job["use_gap"]),
            data.hr,
            h_start=h_start,
            h_rest=params.get("h_rest", 50.0),
            k_linear=params.get("k_linear", 6.0),
            tau=params.get("tau", 1.0),
            beta=params.get("beta", 0.0),
            b_slope=params.get("b_slope", 0.1),
            model=model,
            tau_d=job["tau_d"],
            v0=job["v0"],
            h_max=h_max,
            max_hr_fraction=job["max_hr_fraction"],
            fixed=params,
            max_points=job["max_points"],
        )
    except ValueError as exc:
        return _fail(row, str(exc))

    hits = _bound_hits(result, model, params)
    effective_fixed = dict(job["fixed"])
    if job["h_rest"] is not None:
        effective_fixed["h_rest"] = job["h_rest"]
    return _row_from_result(
        row,
        path,
        model,
        data,
        h_start,
        result,
        effective_fixed,
        hits,
        h_max,
        job.get("sha256"),
        job.get("duplicate_of"),
    )


def _row_from_result(
    row,
    path,
    model,
    data,
    h_start,
    result,
    fixed,
    hits,
    h_max,
    sha256=None,
    duplicate_of=None,
):
    message = result.message
    if hits:
        message = f"{message}; at bound: {', '.join(hits)}"
    start = data.start_time
    row.update(
        file=path,
        filename=Path(path).name,
        activity_id=_activity_id(path),
        sha256=sha256 or "",
        duplicate_of=duplicate_of or "",
        date=start.date().isoformat() if start else "",
        start_time=start.isoformat() if start else "",
        sport=data.sport or "",
        sub_sport=data.sub_sport or "",
        model=model,
        n_points=data.size,
        duration_min=data.duration_min,
        elapsed_min=data.elapsed_min,
        timer_min=data.timer_min,
        pause_min=data.pause_min,
        max_gap_s=data.max_gap_s,
        temp_c=data.avg_temp_c,
        distance_km=data.total_km,
        h_start=h_start,
        h_rest=result.h_rest,
        h_max=h_max,
        k_linear=result.k_linear,
        tau=result.tau,
        beta=result.beta,
        b_slope=result.b_slope,
        m_per_excess_beat=_metres_per_beat(result.k_linear),
        excess_beats_per_km=_excess_beats(result.k_linear),
        rmse=result.rmse,
        mae=result.mae,
        bias=result.bias,
        fixed=_format_fixed(sorted(fixed), fixed),
        status="ok",
        message=message,
        bound=", ".join(hits),
    )
    return row


def _fail(row, message):
    row["status"] = "error"
    row["message"] = message
    return row


def _metres_per_beat(k_linear):
    value = k_to_metres_per_excess_beat(k_linear)
    return value if value != float("inf") else None


def _excess_beats(k_linear):
    return k_to_excess_beats_per_km(k_linear)


def _bound_hits(result, model, fixed):
    """Names of fitted parameters that ended up on a bound."""
    fitted = {"h_rest", "k_linear", "tau"}
    if model == "drift":
        fitted.add("beta")
    elif model == "slow":
        fitted.add("b_slope")
    fitted -= set(fixed)

    hits = []
    for name in sorted(fitted):
        lower, upper = PARAM_BOUNDS[name]
        value = getattr(result, name)
        if value <= lower + 1e-9 or value >= upper - 1e-9:
            hits.append(name)
    return hits


def _format_fixed(names, fixed):
    return " ".join(f"{name}={fixed[name]:g}" for name in names)


def _resolve_format(args):
    if args.format != "auto":
        return args.format
    if args.out or not sys.stdout.isatty():
        return "csv"
    return "table"


def _write_rows(rows, columns, table_columns, args, fixed):
    stream, should_close = _open_output(args)
    try:
        if _resolve_format(args) == "csv":
            _write_csv(rows, stream, columns)
        else:
            _write_table(
                rows,
                table_columns,
                args.model,
                fixed,
                stream,
                h_rest_file=args.metadata_file or args.h_rest_file,
            )
    finally:
        if should_close:
            stream.close()


def _open_output(args):
    if not args.out:
        return sys.stdout, False
    try:
        return open(args.out, "w", newline=""), True
    except OSError as exc:
        raise SystemExit(f"error: could not write {args.out}: {exc}") from exc


def _format_value(column, value):
    if value is None or value == "":
        return ""
    if column in ("n_points", "n_files"):
        return str(int(value))
    if column in (
        "duration_min",
        "elapsed_min",
        "timer_min",
        "pause_min",
        "distance_km",
    ):
        return f"{float(value):.2f}"
    if column in ("max_gap_s", "temp_c"):
        return f"{float(value):.1f}"
    if column in ("rmse", "mae", "bias"):
        return f"{float(value):.3f}"
    if column in (
        "h_start",
        "h_rest",
        "h_max",
        "k_linear",
        "tau",
        "beta",
        "b_slope",
    ):
        return f"{float(value):.6g}"
    if column in ("m_per_excess_beat", "excess_beats_per_km"):
        return f"{float(value):.2f}"
    return str(value)


def _write_csv(rows, stream, columns=CSV_COLUMNS):
    writer = csv.writer(stream)
    writer.writerow(columns)
    for row in rows:
        writer.writerow(
            [_format_value(column, row[column]) for column in columns]
        )


def _write_table(
    rows, table_columns, model, fixed, stream, h_rest_file=None
):
    fixed_text = " ".join(
        f"{name}={value:g}" for name, value in sorted(fixed.items())
    )
    note = ""
    if h_rest_file:
        note = f"   anchors: {Path(h_rest_file).name}"
    print(
        f"model: {model}   fixed: {fixed_text or 'none'}{note}",
        file=stream,
    )
    header = [label for label, _ in table_columns]
    body = [
        [
            _format_value(column, row[column])
            for _, column in table_columns
        ]
        for row in rows
    ]
    widths = [
        max(len(header[i]), *(len(line[i]) for line in body))
        if body
        else len(header[i])
        for i in range(len(header))
    ]
    print(
        "  ".join(value.ljust(width) for value, width in zip(header, widths)),
        file=stream,
    )
    for line in body:
        print(
            "  ".join(
                value.ljust(width) for value, width in zip(line, widths)
            ),
            file=stream,
        )
