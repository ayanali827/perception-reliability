"""Tests of the helpers behind the figures."""
from __future__ import annotations

import numpy as np
import pytest

from evaluate import Matches
from figure_scenes import footprint_of_truth, pick_frames
from figure_style import label, tint


def frame(gt_scores: list[float], false_positives: int = 0) -> Matches:
    """Cars at 10 m, fully visible; NaN = never matched."""
    n = len(gt_scores)
    return Matches(np.full(false_positives, 0.9), np.zeros(false_positives, bool), np.array(gt_scores), np.zeros(n),
                   np.full(n, 10.0), np.zeros(n, bool))


def test_pick_frames() -> None:
    """Frame 2 has most cars but a false positive, frame 1 a miss, so frame 0 is the success."""
    clean = [frame([0.9, 0.8]), frame([0.9, 0.9, np.nan]), frame([0.9] * 4, 1), frame([0.9])]
    fog = [frame([0.9, 0.2]), frame([0.9, 0.9, np.nan]), frame([np.nan, np.nan, 0.9, 0.9]), frame([0.9])]
    assert pick_frames(clean, fog, np.array([0, 1, 0, 3]), 0.3) == {"success": 0, "fog": 2, "miscalibration": 3}


def test_footprint() -> None:
    """A 4 x 2 m box turned by 90 degrees is 2 m long in x and 4 m in y."""
    corners = footprint_of_truth(np.array([10.0, 5, 0, 4, 2, 1.5, np.pi / 2]))
    assert corners.min(axis=0) == pytest.approx([9, 3]) and corners.max(axis=0) == pytest.approx([11, 7])


def test_labels_and_tint() -> None:
    assert label("fog_s5") == "fog 5" and label("miscalibration_2.0deg") == "calib. error 2.0°" and label("clean") == "clean"
    assert tint("#000000", 0.25) == pytest.approx((0.75, 0.75, 0.75))
