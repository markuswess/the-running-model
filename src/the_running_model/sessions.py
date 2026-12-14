"""Predefined sessions for the pace-driven tab."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Segment:
    """One constant-pace block of a session."""

    duration_min: float
    pace_min_per_km: float
    kind: str  # "warmup", "work", "recovery", "cooldown"


WARMUP_MIN = 10.0
WARMUP_PACE = 5.5
WORK_REPS = 5
WORK_MIN = 5.0
WORK_PACE = 3.5
RECOVERY_MIN = 1.0
RECOVERY_PACE = 6.0
COOLDOWN_MIN = 10.0
COOLDOWN_PACE = 5.5


def interval_segments() -> list[Segment]:
    """The example session: 5 x 5 min at 3:30 with 1 min recoveries."""
    segments = [Segment(WARMUP_MIN, WARMUP_PACE, "warmup")]
    for rep in range(WORK_REPS):
        segments.append(Segment(WORK_MIN, WORK_PACE, "work"))
        if rep < WORK_REPS - 1:
            segments.append(Segment(RECOVERY_MIN, RECOVERY_PACE, "recovery"))
    segments.append(Segment(COOLDOWN_MIN, COOLDOWN_PACE, "cooldown"))
    return segments
