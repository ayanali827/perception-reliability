"""Tests of the runtime statistics on known times."""
from __future__ import annotations

import pytest

from profile_runtime import summarise


def test_summary() -> None:
    """Totals 50, 100, 150, 100 ms: mean 100 ms, 10 FPS; only 150 ms is over the 100 ms budget."""
    frames = [{"a": 10.0, "b": 40.0}, {"a": 20.0, "b": 80.0}, {"a": 30.0, "b": 120.0}, {"a": 20.0, "b": 80.0}]
    s = summarise(frames, [50.0, 100.0, 150.0, 100.0], 100)
    assert s["stages_ms"]["a"]["mean"] == 20 and s["stages_ms"]["b"]["p50"] == 80
    assert s["total_ms"]["p95"] == pytest.approx(142.5) and s["fps"] == 10
    assert s["share_over_budget"] == 0.25 and not s["p95_within_budget"]
