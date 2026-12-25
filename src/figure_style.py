"""Colours, names and text helpers shared by all figures.

Colours belong to models: blue PointPillars, orange YOLOv8s, aqua fusion.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

COLOURS = {"pointpillars": "#257de0", "yolov8s": "#f47230", "fusion": "#00b894"}
NAMES = {"pointpillars": "PointPillars (LiDAR)", "yolov8s": "YOLOv8s (camera)", "fusion": "Late fusion"}
INK, INK_2, GRID, BASELINE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
MISSED = "#dc3c3d"
STYLE = {
    "font.size": 9, "axes.titlesize": 10, "axes.titlelocation": "left", "axes.edgecolor": BASELINE,
    "axes.labelcolor": INK_2, "axes.titlecolor": INK, "text.color": INK, "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "lines.linewidth": 2, "lines.markersize": 6, "legend.frameon": False, "svg.fonttype": "none",
    "figure.constrained_layout.use": True}
LABELS = {"fog": "fog", "snow": "snow", "beam_reduction": "fewer beams", "point_dropout": "point dropout",
          "local_dropout": "local dropout", "low_light": "low light", "gaussian_noise": "noise",
          "motion_blur": "motion blur", "occlusion_patch": "occlusion", "black": "camera black",
          "camera_black": "camera black", "miscalibration": "calib. error", "clean": "clean"}


def label(condition: str) -> str:
    """fog_s5 -> "fog 5"; miscalibration_2.0deg -> "calib. error 2.0°"."""
    if condition in LABELS:
        return LABELS[condition]
    base, _, level = condition.rpartition("_")
    return f"{LABELS[base]} {level.removeprefix('s').replace('deg', '°')}"


def tint(colour: str, strength: float) -> tuple[float, float, float]:
    """Mix a colour with white; strength 1 keeps the colour."""
    rgb = matplotlib.colors.to_rgb(colour)
    return tuple(1 - strength * (1 - c) for c in rgb)
