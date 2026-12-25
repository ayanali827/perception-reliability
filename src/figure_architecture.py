"""Architecture diagram: the evaluated framework, and the BEV-fusion production target."""
from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from figure_style import COLOURS, INK, INK_2, tint

GREY = "#666666"
TITLE, LINE = 2.9, 1.75      # height of a title and of a body line, in diagram units


def box(ax: plt.Axes, x: float, y: float, w: float, h: float, title: str, body: str = "", colour: str = GREY) -> None:
    """Rounded box with its lower left corner at (x, y); ``body`` is smaller text under the title."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", facecolor=tint(colour, 0.14),
                                edgecolor=colour, linewidth=1.3))
    if body:
        top = y + h / 2 + (TITLE + LINE * (body.count("\n") + 1)) / 2
        ax.text(x + w / 2, top, title, ha="center", va="top", fontsize=9, fontweight="bold")
        ax.text(x + w / 2, top - TITLE, body, ha="center", va="top", fontsize=7.6, color=INK_2, linespacing=1.45)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=9, fontweight="bold")


def arrow(ax: plt.Axes, *points: tuple[float, float]) -> None:
    """Arrow through the given points; only the last part has a head."""
    for a, b in zip(points[:-2], points[1:-1]):
        ax.plot(*zip(a, b), color=INK_2, linewidth=1.3, solid_capstyle="round")
    ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>", mutation_scale=10, color=INK_2,
                                 linewidth=1.3, shrinkA=0, shrinkB=0))


def panel(ax: plt.Axes, title: str, height: float) -> None:
    ax.set(xlim=(-0.5, 100.5), ylim=(0, height))
    ax.set_title(title, fontsize=11, color=INK)
    ax.axis("off")


def framework(ax: plt.Axes) -> None:
    """Panel (a)."""
    blue, orange, aqua = (COLOURS[m] for m in ("pointpillars", "yolov8s", "fusion"))
    panel(ax, "(a) Evaluation framework built in this work", 48)
    box(ax, 0, 29, 12, 9, "Camera", colour=orange)
    box(ax, 0, 11, 12, 9, "LiDAR", colour=blue)
    box(ax, 17, 8, 20, 33, "Test conditions", "fog, snow\nlow light, noise, motion blur\nocclusion\nfewer beams, point dropout\n"
        "camera black\nextrinsic rotation\n\nseverity 1 / 3 / 5")
    box(ax, 42, 29, 14, 9, "YOLOv8s", "2D boxes", orange)
    box(ax, 42, 11, 14, 9, "PointPillars", "3D boxes", blue)
    box(ax, 61, 11, 14, 27, "Late fusion", "project 3D boxes\ninto the image\n\nHungarian match\n\nnoisy-OR score", aqua)
    box(ax, 80, 24, 20, 20, "Evaluation harness", "accuracy: AP, recall\nrobustness: RCE\nreliability: D-ECE, AUROC,\nsilent misses\nruntime: latency, memory")
    box(ax, 80, 3, 20, 17, "Runtime monitors", "LiDAR–camera match rate\nLiDAR point density\nimage brightness, contrast")
    for y in (33.5, 15.5):
        arrow(ax, (12, y), (17, y))
        arrow(ax, (37, y), (42, y))
        arrow(ax, (56, y), (61, y))
    arrow(ax, (75, 33.5), (80, 33.5))
    arrow(ax, (75, 15.5), (80, 15.5))
    arrow(ax, (58.5, 15.5), (58.5, 42.5), (80, 42.5))
    ax.plot([58.5, 58.5], [15.5, 33.5], "o", color=INK_2, markersize=4)
    ax.text(69, 43.2, "single-sensor results", ha="center", va="bottom", fontsize=7.6, color=INK_2)
    arrow(ax, (27, 8), (27, 5.2), (80, 5.2))
    ax.text(53.5, 4.4, "sensor data", ha="center", va="top", fontsize=7.6, color=INK_2)


def production_target(ax: plt.Axes) -> None:
    """Panel (b)."""
    blue, orange, aqua = (COLOURS[m] for m in ("pointpillars", "yolov8s", "fusion"))
    panel(ax, "(b) Proposed production target: BEV fusion (not implemented here)", 34)
    top, bottom, h = 20, 4, 10
    for x, title, w in ((0, "Camera", 10), (14, "Camera\nencoder", 12), (30, "View\ntransform", 12), (46, "Camera\nBEV", 11)):
        box(ax, x, top, w, h, title, colour=orange)
    for x, title, w in ((0, "LiDAR", 10), (14, "LiDAR\nencoder", 12), (46, "LiDAR\nBEV", 11)):
        box(ax, x, bottom, w, h, title, colour=blue)
    for x, title, w in ((62, "Concat", 9), (75, "BEV\nfuser", 9), (88, "Detection\nhead", 12)):
        box(ax, x, 12, w, h, title, colour=aqua)
    for a, b in ((10, 14), (26, 30), (42, 46)):
        arrow(ax, (a, top + h / 2), (b, top + h / 2))
    arrow(ax, (10, bottom + h / 2), (14, bottom + h / 2))
    arrow(ax, (26, bottom + h / 2), (46, bottom + h / 2))
    arrow(ax, (57, top + h / 2), (66.5, top + h / 2), (66.5, 22))
    arrow(ax, (57, bottom + h / 2), (66.5, bottom + h / 2), (66.5, 12))
    arrow(ax, (71, 17), (75, 17))
    arrow(ax, (84, 17), (88, 17))


def architecture() -> plt.Figure:
    """Both panels, one above the other."""
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 7.4), height_ratios=[48, 34])
    framework(axes[0])
    production_target(axes[1])
    fig.get_layout_engine().set(hspace=0.06)
    return fig
