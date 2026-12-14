import pytest

from the_running_model.sessions import (
    COOLDOWN_MIN,
    COOLDOWN_PACE,
    RECOVERY_MIN,
    RECOVERY_PACE,
    WARMUP_MIN,
    WARMUP_PACE,
    WORK_MIN,
    WORK_PACE,
    WORK_REPS,
    interval_segments,
)


def test_interval_session_structure():
    segments = interval_segments()
    assert [seg.kind for seg in segments] == (
        ["warmup"]
        + ["work", "recovery"] * (WORK_REPS - 1)
        + ["work"]
        + ["cooldown"]
    )
    assert sum(seg.duration_min for seg in segments) == pytest.approx(
        WARMUP_MIN + WORK_REPS * WORK_MIN + (WORK_REPS - 1) * RECOVERY_MIN
        + COOLDOWN_MIN
    )


def test_interval_session_paces():
    segments = interval_segments()
    work = [seg for seg in segments if seg.kind == "work"]
    recovery = [seg for seg in segments if seg.kind == "recovery"]
    assert len(work) == WORK_REPS
    assert len(recovery) == WORK_REPS - 1
    assert all(seg.pace_min_per_km == WORK_PACE for seg in work)
    assert all(seg.pace_min_per_km == RECOVERY_PACE for seg in recovery)
    assert segments[0].pace_min_per_km == WARMUP_PACE
    assert segments[-1].pace_min_per_km == COOLDOWN_PACE
