"""Loading heart-rate/pace data from CSV and FIT files."""

from __future__ import annotations

import csv
import io
import math
import re
from dataclasses import dataclass
from datetime import datetime

import numpy as np

REQUIRED_COLUMNS = "pace_min_per_km, hr_bpm"
RUN_COLUMNS = "time, pace, hr"
RUN_FORMATS = f"{RUN_COLUMNS}, a Garmin export, or a FIT file"

_TIME_MIN_KEYS = {"time", "time_min", "t", "elapsed_min", "elapsed"}
_TIME_S_KEYS = {"time_s", "seconds", "elapsed_s"}
_PACE_KEYS = {
    "pace",
    "pace_min",
    "pace_min_km",
    "pace_min_per_km",
    "min_per_km",
}
_HR_KEYS = {
    "hr",
    "hr_bpm",
    "heart_rate",
    "heart_rate_bpm",
    "heartrate",
}
_DISTANCE_KEYS = {"distance", "distance_km", "distancekm", "dist_km", "dist"}
_DURATION_KEYS = {"duration", "duration_s", "durations"}
_GARMIN_PACE_KEYS = (
    "originalpace",
    "original_pace",
    "calculatedpace",
    "calculated_pace",
)
_GAP_KEYS = (
    "calculatedgradeadjustedpace",
    "calculated_grade_adjusted_pace",
    "gradeadjustedpace",
    "grade_adjusted_pace",
)


def _normalise_header(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")


def _decode_payload(payload: bytes) -> str:
    if not payload:
        raise ValueError("file is empty")
    try:
        return payload.decode("utf-8-sig")
    except UnicodeDecodeError:
        return payload.decode("latin-1")


def _find_column(header: list[str], keys: set[str]):
    return next((i for i, key in enumerate(header) if key in keys), None)


def _column_floats_optional(rows, idx) -> np.ndarray:
    values = np.full(len(rows) - 1, np.nan)
    for i, row in enumerate(rows[1:]):
        try:
            values[i] = float(row[idx])
        except (IndexError, TypeError, ValueError):
            pass
    return values


def _column_floats_required(rows, idx, name) -> np.ndarray:
    values = np.empty(len(rows) - 1)
    for i, row in enumerate(rows[1:], start=2):
        try:
            values[i - 2] = float(row[idx])
        except (IndexError, TypeError, ValueError) as exc:
            raise ValueError(f"row {i}: {name} must be numeric") from exc
    return values


@dataclass(frozen=True)
class SteadyStateData:
    """Steady-state observations: pace in min/km and heart rate in bpm."""

    pace: np.ndarray
    hr: np.ndarray
    source: str = ""

    @property
    def size(self) -> int:
        return int(self.pace.size)

    def pace_range(self) -> tuple[float, float]:
        return float(np.min(self.pace)), float(np.max(self.pace))


@dataclass(frozen=True)
class RunData:
    """A real run time series: time in min, pace in min/km, HR in bpm."""

    time_min: np.ndarray
    pace: np.ndarray
    hr: np.ndarray
    distance_km: np.ndarray | None = None
    pace_grade_adjusted: np.ndarray | None = None
    gap_estimated: bool = False
    source: str = ""
    start_time: datetime | None = None
    sport: str | None = None
    sub_sport: str | None = None
    elapsed_min: float | None = None
    timer_min: float | None = None
    pause_min: float | None = None
    max_gap_s: float | None = None
    avg_temp_c: float | None = None

    @property
    def size(self) -> int:
        return int(self.time_min.size)

    @property
    def duration_min(self) -> float:
        return float(self.time_min[-1] - self.time_min[0])

    @property
    def total_km(self) -> float | None:
        if self.distance_km is None:
            return None
        return float(self.distance_km[-1] - self.distance_km[0])

    def pace_range(self) -> tuple[float, float]:
        return float(np.min(self.pace)), float(np.max(self.pace))

    def pace_for(self, use_grade_adjusted: bool = False) -> np.ndarray:
        if use_grade_adjusted and self.pace_grade_adjusted is not None:
            return self.pace_grade_adjusted
        return self.pace


def parse_steady_state_csv(
    payload: bytes, source: str = "uploaded CSV"
) -> SteadyStateData:
    """Parse a CSV with one steady-state observation per row.

    Accepted columns are ``pace_min_per_km``/``pace`` and ``hr_bpm``/``hr``
    (case and separator insensitive). Extra columns are ignored.
    """
    text = _decode_payload(payload)
    rows = [row for row in _read_rows(text) if any(cell.strip() for cell in row)]
    if len(rows) < 2:
        raise ValueError(
            f"expected a header and at least one data row; "
            f"columns: {REQUIRED_COLUMNS}"
        )

    header = [_normalise_header(cell) for cell in rows[0]]
    pace_idx = _find_column(header, _PACE_KEYS)
    hr_idx = _find_column(header, _HR_KEYS)
    if pace_idx is None or hr_idx is None:
        raise ValueError(
            f"missing pace or heart-rate column; use {REQUIRED_COLUMNS}"
        )

    pace = []
    hr = []
    for line_no, row in enumerate(rows[1:], start=2):
        try:
            pace_value = float(row[pace_idx])
            hr_value = float(row[hr_idx])
        except (IndexError, TypeError, ValueError) as exc:
            raise ValueError(
                f"row {line_no}: pace and heart rate must be numeric"
            ) from exc
        if not math.isfinite(pace_value) or not math.isfinite(hr_value):
            raise ValueError(f"row {line_no}: values must be finite")
        if pace_value <= 0 or hr_value <= 0:
            raise ValueError(f"row {line_no}: pace and heart rate must be positive")
        pace.append(pace_value)
        hr.append(hr_value)

    if not pace:
        raise ValueError("no data rows found")

    return SteadyStateData(
        pace=np.asarray(pace, dtype=float),
        hr=np.asarray(hr, dtype=float),
        source=source,
    )


def parse_run_file(
    payload: bytes,
    source: str = "uploaded file",
    *,
    pause_policy: str = "keep",
    max_gap_s: float = 5.0,
    crc_check: str = "disabled",
) -> RunData:
    """Parse a run time series from a CSV export or a binary FIT file.

    ``pause_policy`` and ``max_gap_s`` apply to FIT files only.  ``keep``
    uses elapsed wall-clock time; ``compress`` removes recording gaps larger
    than ``max_gap_s`` from the time axis.  ``crc_check`` is one of
    ``disabled``, ``warn`` or ``raise``.
    """
    if is_fit_payload(payload):
        return parse_run_fit(
            payload,
            source=source,
            pause_policy=pause_policy,
            max_gap_s=max_gap_s,
            crc_check=crc_check,
        )
    return parse_run_csv(payload, source=source)


def is_fit_payload(payload: bytes) -> bool:
    """True if the payload starts with a FIT file header."""
    return len(payload) >= 12 and payload[8:12] == b".FIT"


def parse_run_csv(payload: bytes, source: str = "uploaded CSV") -> RunData:
    """Parse a run time series.

    Supports the simple ``time, pace, hr`` format (time in minutes, pace in
    min/km) and Garmin-style exports with ``Duration``, ``Distance``,
    ``HeartRate`` and ``OriginalPace`` columns.  Garmin pace is interpreted as
    seconds per kilometre and converted to min/km.
    """
    text = _decode_payload(payload)
    rows = [row for row in _read_rows(text) if any(cell.strip() for cell in row)]
    if len(rows) < 3:
        raise ValueError(
            f"expected a header and at least two data rows; use {RUN_FORMATS}"
        )

    header = [_normalise_header(cell) for cell in rows[0]]
    if _is_garmin_header(header):
        return _parse_garmin_run(rows, header, source)
    return _parse_simple_run(rows, header, source)


def _is_garmin_header(header: list[str]) -> bool:
    has_hr = "heartrate" in header or "heart_rate" in header
    has_pace = any(
        key in header for key in (*_GARMIN_PACE_KEYS, *_GAP_KEYS)
    )
    return "duration" in header and has_hr and (has_pace or "distance" in header)


def _parse_simple_run(rows, header, source) -> RunData:
    time_idx = _find_column(header, _TIME_MIN_KEYS)
    time_is_seconds = False
    if time_idx is None:
        time_idx = _find_column(header, _TIME_S_KEYS)
        time_is_seconds = time_idx is not None
    pace_idx = _find_column(header, _PACE_KEYS)
    hr_idx = _find_column(header, _HR_KEYS)
    distance_idx = _find_column(header, _DISTANCE_KEYS)
    gap_idx = _find_column(header, _GAP_KEYS)
    if time_idx is None or pace_idx is None or hr_idx is None:
        raise ValueError(
            f"missing time, pace or heart-rate column; use {RUN_COLUMNS}"
        )

    times = _column_floats_required(rows, time_idx, "time")
    paces = _column_floats_required(rows, pace_idx, "pace")
    hrs = _column_floats_required(rows, hr_idx, "heart rate")
    if time_is_seconds:
        times = times / 60.0

    if np.any(~np.isfinite(times)) or np.any(times < 0):
        raise ValueError("time values must be finite and non-negative")
    if np.any(~np.isfinite(paces)) or np.any(paces <= 0):
        raise ValueError("pace values must be finite and positive")
    if np.any(~np.isfinite(hrs)) or np.any(hrs <= 0):
        raise ValueError("heart-rate values must be finite and positive")

    distances = None
    if distance_idx is not None:
        distances = _column_floats_optional(rows, distance_idx)
        if np.all(np.isfinite(distances)) and np.all(np.diff(distances) >= 0):
            distances = distances - distances[0]
        else:
            distances = None

    gap = None
    if gap_idx is not None:
        candidate = _column_floats_optional(rows, gap_idx)
        if np.all(np.isfinite(candidate)) and np.all(candidate > 0):
            gap = candidate

    order = np.argsort(times)
    times = times[order]
    paces = paces[order]
    hrs = hrs[order]
    if distances is not None:
        distances = distances[order]
    if gap is not None:
        gap = gap[order]
    if np.any(np.diff(times) <= 0):
        raise ValueError("time values must be strictly increasing")

    return RunData(
        time_min=times - times[0],
        pace=paces,
        hr=hrs,
        distance_km=distances,
        pace_grade_adjusted=gap,
        source=source,
    )


def _parse_garmin_run(rows, header, source) -> RunData:
    duration_idx = _find_column(header, _DURATION_KEYS)
    hr_idx = _find_column(header, _HR_KEYS)
    distance_idx = _find_column(header, _DISTANCE_KEYS)
    if duration_idx is None or hr_idx is None:
        raise ValueError(
            f"missing Duration or HeartRate column; use {RUN_FORMATS}"
        )

    durations = _column_floats_required(rows, duration_idx, "Duration")
    if np.any(durations < 0):
        raise ValueError("Duration values must be non-negative")

    # Some exports store cumulative duration; others store per-sample
    # duration.  A strictly increasing Duration column is cumulative.
    if np.all(np.diff(durations) > 0):
        time_s = durations
    else:
        time_s = np.cumsum(durations)
    time_min = (time_s - time_s[0]) / 60.0

    keep = np.concatenate(([True], np.diff(time_min) > 0))
    if np.count_nonzero(keep) < 2:
        raise ValueError("at least two distinct time values are required")
    time_min = time_min[keep]
    durations = durations[keep]

    distance_km = None
    if distance_idx is not None:
        raw_distance = _column_floats_optional(rows, distance_idx)[keep]
        if np.all(np.isfinite(raw_distance)) and np.all(
            np.diff(raw_distance) >= 0
        ):
            distance_km = raw_distance - raw_distance[0]

    raw_hr = _column_floats_optional(rows, hr_idx)[keep]
    valid_hr = np.isfinite(raw_hr) & (raw_hr > 0) & (raw_hr < 250)
    if not valid_hr.any():
        raise ValueError("no valid HeartRate values found")
    hr = np.interp(time_min, time_min[valid_hr], raw_hr[valid_hr])

    pace = _pace_from_keys(
        rows, header, keep, time_min, _GARMIN_PACE_KEYS
    )
    gap = _pace_from_keys(rows, header, keep, time_min, _GAP_KEYS)
    if pace is None and gap is not None:
        pace = gap
    if pace is None and distance_km is not None:
        pace = _pace_from_distance(time_min, distance_km)
    if pace is None:
        raise ValueError(
            "no valid pace column found; use OriginalPace or Distance"
        )

    return RunData(
        time_min=time_min,
        pace=pace,
        hr=hr,
        distance_km=distance_km,
        pace_grade_adjusted=gap,
        source=source,
    )


def parse_run_fit(
    payload: bytes,
    source: str = "uploaded FIT",
    *,
    pause_policy: str = "keep",
    max_gap_s: float = 5.0,
    crc_check: str = "disabled",
) -> RunData:
    """Parse the ``record`` messages of a Garmin FIT file.

    Time, speed, distance, heart rate and altitude are read from the FIT
    record messages.  Pace comes from the recorded speed (or from the
    distance profile when speed is missing).  If the file carries an
    elevation profile, an approximate grade-adjusted pace is derived from
    it.  FIT timestamps have one-second resolution, so duplicate or
    non-increasing timestamps are dropped.

    Session metadata (sport, start time, elapsed/timer time) and record
    temperature are read when present.  ``pause_policy="compress"`` removes
    recording gaps above ``max_gap_s`` from the time axis; ``keep`` uses
    elapsed time and integrates across them.
    """
    if pause_policy not in ("keep", "compress"):
        raise ValueError("pause_policy must be 'keep' or 'compress'")
    fitdecode = _import_fitdecode()
    (
        times_s,
        speeds,
        distances,
        hrs,
        elevations,
        temps,
        session,
        file_id,
        record_start,
    ) = _read_fit_records(fitdecode, payload, crc_check)
    if len(times_s) < 3:
        raise ValueError("FIT file contains fewer than three record samples")

    times = np.asarray(times_s, dtype=float)
    if not np.all(np.isfinite(times)) or np.any(np.diff(times) < 0):
        raise ValueError("FIT record timestamps are not increasing")
    keep = np.concatenate(([True], np.diff(times) > 0))
    if np.count_nonzero(keep) < 2:
        raise ValueError("FIT file contains fewer than two distinct timestamps")
    times = times[keep]
    raw_elapsed_min = (times[-1] - times[0]) / 60.0

    gaps = np.diff(times)
    positive = gaps[gaps > 0]
    median_dt = float(np.median(positive)) if positive.size else 1.0
    threshold = max(float(max_gap_s), 3.0 * median_dt)
    paused_s = np.where(gaps > threshold, gaps - median_dt, 0.0)
    pause_gap_s = float(np.sum(paused_s))
    max_gap = float(np.max(gaps)) if gaps.size else 0.0
    if pause_policy == "compress" and pause_gap_s > 0.0:
        shift = np.concatenate(([0.0], np.cumsum(paused_s)))
        times = times - shift
    time_min = (times - times[0]) / 60.0

    raw_distance = np.asarray(distances, dtype=float)[keep]
    distance_km = None
    if np.all(np.isfinite(raw_distance)) and np.all(
        np.diff(raw_distance) >= 0
    ):
        distance_km = raw_distance - raw_distance[0]

    raw_hr = np.asarray(hrs, dtype=float)[keep]
    valid_hr = np.isfinite(raw_hr) & (raw_hr > 0) & (raw_hr < 250)
    if not valid_hr.any():
        raise ValueError("no valid heart-rate samples found in the FIT file")
    hr = np.interp(time_min, time_min[valid_hr], raw_hr[valid_hr])

    pace = _pace_from_speed(np.asarray(speeds, dtype=float)[keep], time_min)
    if pace is None and distance_km is not None:
        pace = _pace_from_distance(time_min, distance_km)
    if pace is None:
        raise ValueError(
            "no usable speed or distance samples found in the FIT file"
        )

    gap = None
    elevation = np.asarray(elevations, dtype=float)[keep]
    gap_distance = distance_km
    if gap_distance is None:
        gap_distance = _distance_from_pace(time_min, pace)
    if gap_distance is not None:
        gap = estimate_grade_adjusted_pace(pace, gap_distance, elevation)

    session_elapsed = _session_minutes(session, "total_elapsed_time")
    session_timer = _session_minutes(session, "total_timer_time")
    if session_elapsed is not None:
        elapsed_min = session_elapsed
    else:
        elapsed_min = raw_elapsed_min
    if session_timer is not None:
        timer_min = session_timer
    elif pause_policy == "compress":
        timer_min = float(time_min[-1] - time_min[0])
    else:
        timer_min = max(0.0, raw_elapsed_min - pause_gap_s / 60.0)
    if session_elapsed is not None and session_timer is not None:
        pause_min = max(0.0, session_elapsed - session_timer)
    else:
        pause_min = pause_gap_s / 60.0

    finite_temps = np.asarray(temps, dtype=float)
    finite_temps = finite_temps[np.isfinite(finite_temps)]
    avg_temp = float(np.mean(finite_temps)) if finite_temps.size else None

    start_time = session.get("start_time") or record_start
    if start_time is None:
        start_time = file_id.get("time_created")

    return RunData(
        time_min=time_min,
        pace=pace,
        hr=hr,
        distance_km=distance_km,
        pace_grade_adjusted=gap,
        gap_estimated=gap is not None,
        source=source,
        start_time=start_time,
        sport=session.get("sport"),
        sub_sport=session.get("sub_sport"),
        elapsed_min=elapsed_min,
        timer_min=timer_min,
        pause_min=pause_min,
        max_gap_s=max_gap,
        avg_temp_c=avg_temp,
    )


def _session_minutes(session, key):
    value = session.get(key)
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value) / 60.0


def _import_fitdecode():
    try:
        import fitdecode
    except ImportError as exc:  # pragma: no cover - depends on the build
        raise ValueError(
            "FIT files are not supported in this build; "
            "export the run as CSV instead"
        ) from exc
    return fitdecode


def _read_fit_records(fitdecode, payload: bytes, crc_check="disabled"):
    """Collect record values and session metadata from a FIT byte string."""
    times_s: list[float] = []
    speeds: list[float] = []
    distances: list[float] = []
    hrs: list[float] = []
    elevations: list[float] = []
    temps: list[float] = []
    session: dict = {}
    file_id: dict = {}
    start = None
    check = _crc_check(fitdecode, crc_check)
    try:
        with fitdecode.FitReader(
            io.BytesIO(payload),
            processor=fitdecode.StandardUnitsDataProcessor(),
            check_crc=check,
        ) as fit:
            for frame in fit:
                if frame.frame_type != fitdecode.FIT_FRAME_DATA:
                    continue
                if frame.name == "session":
                    session = {
                        field.name: field.value for field in frame.fields
                    }
                    continue
                if frame.name == "file_id":
                    file_id = {
                        field.name: field.value for field in frame.fields
                    }
                    continue
                if frame.name != "record":
                    continue
                values = {field.name: field.value for field in frame.fields}
                timestamp = values.get("timestamp")
                if timestamp is None:
                    continue
                if start is None:
                    start = timestamp
                times_s.append((timestamp - start).total_seconds())
                speeds.append(_first_finite(values, "enhanced_speed", "speed"))
                distances.append(_first_finite(values, "distance"))
                hrs.append(_first_finite(values, "heart_rate"))
                elevations.append(
                    _first_finite(values, "enhanced_altitude", "altitude")
                )
                temps.append(_first_finite(values, "temperature"))
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(
            f"could not read the FIT file ({type(exc).__name__}: {exc})"
        ) from exc
    return (
        times_s,
        speeds,
        distances,
        hrs,
        elevations,
        temps,
        session,
        file_id,
        start,
    )


def _crc_check(fitdecode, mode):
    allowed = {
        "disabled": fitdecode.CrcCheck.DISABLED,
        "warn": fitdecode.CrcCheck.WARN,
        "raise": fitdecode.CrcCheck.RAISE,
    }
    if mode not in allowed:
        raise ValueError("crc_check must be disabled, warn or raise")
    return allowed[mode]


def _first_finite(values: dict, *names) -> float:
    for name in names:
        value = values.get(name)
        if isinstance(value, (int, float)) and math.isfinite(value):
            return float(value)
    return math.nan


def _pace_from_speed(speed_kmh, time_min):
    """Convert recorded km/h to min/km, interpolating invalid samples."""
    with np.errstate(divide="ignore", invalid="ignore"):
        pace = 60.0 / speed_kmh
    valid = np.isfinite(pace) & (pace >= 2.0) & (pace <= 30.0)
    if not valid.any():
        return None
    return np.interp(time_min, time_min[valid], pace[valid])


def _distance_from_pace(time_min, pace):
    """Integrate pace into a cumulative distance in km."""
    if pace.size < 2:
        return None
    mid_pace = 0.5 * (pace[:-1] + pace[1:])
    steps = np.diff(time_min) / mid_pace
    if not np.all(np.isfinite(steps)) or np.any(steps < 0):
        return None
    return np.concatenate(([0.0], np.cumsum(steps)))


def estimate_grade_adjusted_pace(pace, distance_km, elevation_m):
    """Estimate a flat-equivalent pace from the elevation profile.

    The vertical profile is smoothed over roughly 20 m, the grade is taken
    as a central difference over roughly 50 m, and the flat-equivalent speed
    follows Minetti's energy-cost polynomial for uphill and downhill running.
    """
    pace = np.asarray(pace, dtype=float)
    distance = np.asarray(distance_km, dtype=float)
    elevation = np.asarray(elevation_m, dtype=float)
    if distance.size != pace.size or elevation.size != pace.size:
        return None
    if not np.all(np.isfinite(distance)) or not np.all(np.isfinite(elevation)):
        return None
    if distance[-1] - distance[0] < 0.05:
        return None

    smoothed = _moving_average(
        elevation, _window_for_span(distance, span_km=0.02)
    )
    half = 0.025
    lo = np.clip(distance - half, distance[0], distance[-1])
    hi = np.clip(distance + half, distance[0], distance[-1])
    rise = np.interp(hi, distance, smoothed) - np.interp(
        lo, distance, smoothed
    )
    run_m = (hi - lo) * 1000.0
    with np.errstate(divide="ignore", invalid="ignore"):
        grade = np.where(run_m > 1.0, rise / run_m, 0.0)
    grade = np.clip(grade, -0.25, 0.25)

    flat_cost = 3.6
    factor = np.clip(_minetti_cost(grade) / flat_cost, 0.6, 3.0)
    return pace / factor


def _minetti_cost(grade):
    """Metabolic cost of running (J/kg/m) from Minetti et al. (2002)."""
    g = np.asarray(grade, dtype=float)
    return (
        155.4 * g**5
        - 30.4 * g**4
        - 43.3 * g**3
        + 46.3 * g**2
        + 19.5 * g
        + 3.6
    )


def _moving_average(values, window: int):
    """Centred moving average with edge padding."""
    values = np.asarray(values, dtype=float)
    window = max(1, int(window))
    if window % 2 == 0:
        window += 1
    if window == 1 or values.size == 0:
        return values
    kernel = np.ones(window, dtype=float) / window
    padded = np.pad(values, window // 2, mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _window_for_span(distance, span_km: float) -> int:
    if distance.size < 2:
        return 1
    spacing = float(np.median(np.diff(distance)))
    if not math.isfinite(spacing) or spacing <= 0:
        return 1
    window = max(1, int(round(span_km / spacing)))
    if window % 2 == 0:
        window += 1
    return window


def _pace_from_keys(rows, header, keep, time_min, keys):
    for key in keys:
        idx = _find_column(header, {key})
        if idx is None:
            continue
        raw = _column_floats_optional(rows, idx)[keep] / 60.0
        valid = np.isfinite(raw) & (raw >= 2.0) & (raw <= 30.0)
        if valid.any():
            return np.interp(time_min, time_min[valid], raw[valid])
    return None


def _pace_from_distance(time_min, distance_km):
    dt = np.diff(time_min)
    dd = np.diff(distance_km)
    with np.errstate(divide="ignore", invalid="ignore"):
        pace_mid = dt / dd
    valid = (
        np.isfinite(pace_mid)
        & (pace_mid >= 2.0)
        & (pace_mid <= 30.0)
        & (dd > 0)
    )
    if not valid.any():
        return None
    time_mid = 0.5 * (time_min[1:] + time_min[:-1])
    return np.interp(time_min, time_mid[valid], pace_mid[valid])


def _read_rows(text: str):
    try:
        dialect = csv.Sniffer().sniff("\n".join(text.splitlines()[:10]))
    except csv.Error:
        dialect = csv.excel
    return list(csv.reader(io.StringIO(text), dialect))
