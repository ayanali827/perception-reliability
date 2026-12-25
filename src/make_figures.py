"""All figures of the report, saved as 300 dpi PNG and as SVG in ``figures/``.

Every number comes from the JSON files in ``results/``. Only the example scenes
(``figure_scenes.py``) also read frames and cached detections, because they show them.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from common import load_config, make_parser, project_path, setup_logging
from figure_architecture import architecture
from figure_scenes import scenes
from figure_style import BASELINE, COLOURS, INK, INK_2, LABELS, NAMES, STYLE, label, tint

AP_KEYS = {"pointpillars": "ap_3d", "yolov8s": "ap_2d_iou50", "fusion": "ap_3d"}
AP_NAMES = {"pointpillars": "PointPillars, 3D AP", "yolov8s": "YOLOv8s, 2D AP", "fusion": "Late fusion, 3D AP"}

def read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def car_ap(result: dict[str, Any], key: str) -> float:
    """Car moderate AP, R40."""
    return result["metrics"][key]["Car"]["r40"]["moderate"]


def worst_condition(folder: Path) -> str:
    """Condition with the lowest Car moderate 3D AP."""
    return min((p.stem for p in folder.glob("*_s[135].json")), key=lambda c: car_ap(read(folder / f"{c}.json"), "ap_3d"))


def reliability_diagrams(results: Path) -> plt.Figure:
    """Precision against confidence, clean and worst condition, for LiDAR and fusion."""
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2), height_ratios=[3, 1], sharex=True, sharey="row")
    for (top, bottom), model in zip(axes.T, ("pointpillars", "fusion")):
        top.plot([0, 1], [0, 1], color=BASELINE, linewidth=1, linestyle=":", zorder=1, label="perfect calibration")
        colour, width = COLOURS[model], 0.04
        for side, (condition, dash, face) in enumerate((("clean", "-", colour),
                                                       (worst_condition(results / model), "--", "white"))):
            ece = read(results / model / f"{condition}.json")["metrics"]["car"]["d_ece"]
            bins = [b for b in ece["bins"] if b["count"]]
            top.plot([b["mean_confidence"] for b in bins], [b["precision"] for b in bins], dash, marker="o",
                     color=colour, markerfacecolor=face, label=f"{label(condition)}: D-ECE {ece['value']:.3f}")
            bottom.bar([(b["low"] + b["high"]) / 2 + (side - 0.5) * width for b in ece["bins"]],
                       [b["count"] / ece["num_detections"] for b in ece["bins"]], width * 0.85, facecolor=face,
                       edgecolor=colour, linewidth=1)
        top.set_title(NAMES[model])
        top.legend(loc="upper left")
        bottom.set_xlabel("Confidence score")
    axes[0, 0].set(ylabel="Precision (3D IoU ≥ 0.7)", xlim=(0, 1), ylim=(0, 1.02))
    axes[1, 0].set_ylabel("Share of\ndetections")
    return fig


def monitor_correlation(results: Path) -> plt.Figure:
    """Mean monitor signal against AP, one point per condition."""
    signals = read(results / "monitors" / "summary.json")["signals"]
    titles = {"zone_density": ("Point density, safety zone", "points / m²"),
              "points_in_view": ("LiDAR points in camera view", "points per frame"),
              "match_rate": ("LiDAR–camera match rate", "mean share of LiDAR cars matched"),
              "brightness": ("Image brightness", "mean grey value (0–1)"),
              "contrast": ("Image contrast", "std of grey values (0–1)")}
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.4))
    for ax, (name, (title, unit)) in zip(axes.flat, titles.items()):
        s = signals[name]
        colour = COLOURS[s["model"]]
        for c in s["conditions"]:
            clean = c["condition"] == "clean"
            ax.plot(c["mean"], c["ap"], "D" if clean else "o", color=INK if clean else colour, markeredgecolor="white",
                    markersize=8 if clean else 7, zorder=4 if clean else 3)
        ax.set_title(f"{title}\nSpearman {s['spearman']:.2f}, Pearson {s['pearson']:.2f}")
        ax.set(xlabel=unit, ylabel=f"{'2D' if s['model'] == 'yolov8s' else '3D'} AP, {NAMES[s['model']]}", ylim=(-4, 100))
        ax.margins(x=0.12)
        label_points(ax, s["conditions"])
    legend = axes.flat[-1]
    legend.axis("off")
    for model in ("pointpillars", "fusion", "yolov8s"):
        legend.plot([], [], "o", color=COLOURS[model], label=NAMES[model])
    legend.plot([], [], "D", color=INK, label="clean data")
    legend.legend(loc="upper left", title="One point per condition\n(severity 1, 3, 5)", alignment="left")
    return fig


def label_points(ax: plt.Axes, conditions: list[dict[str, Any]], drop: float = 8.0) -> None:
    """Name the points whose AP is more than ``drop`` below clean, where a label covers nothing."""
    ax.figure.canvas.draw()
    clean = next(c["ap"] for c in conditions if c["condition"] == "clean")
    points = ax.transData.transform([(c["mean"], c["ap"]) for c in conditions])
    used: list[Any] = []
    for c in sorted(conditions, key=lambda c: c["ap"]):
        if clean - c["ap"] < drop:
            continue
        for x, y, side, vertical in ((7, 0, "left", "center"), (-7, 0, "right", "center"),
                                     (0, 7, "center", "bottom"), (0, -7, "center", "top")):
            text = ax.annotate(label(c["condition"]), (c["mean"], c["ap"]), xytext=(x, y), textcoords="offset points",
                               ha=side, va=vertical, fontsize=7, color=INK_2)
            box = text.get_window_extent().padded(2)
            inside = ax.bbox.x0 <= box.x0 and box.x1 <= ax.bbox.x1
            if inside and not any(box.overlaps(o) for o in used) and not box.count_contains(points):
                used.append(box)
                break
            text.remove()


def corruption_names(results: Path) -> list[str]:
    """All corruptions in the order of the label table."""
    present = {p.stem.rpartition("_")[0] for p in (results / "fusion").glob("*_s[135].json")}
    return [c for c in LABELS if c in present]


def severities(folder: Path, corruption: str) -> dict[int, dict[str, Any]]:
    """Severity -> result, with clean data as severity 0. Only {0: clean} if the model was not hit."""
    runs = {int(p.stem.rpartition("_s")[2]): read(p) for p in sorted(folder.glob(f"{corruption}_s*.json"))}
    return {0: read(folder / "clean.json"), **runs}


def ap_vs_severity(results: Path) -> plt.Figure:
    """Car moderate AP against severity, one panel per corruption."""
    fig, axes = plt.subplots(3, 3, figsize=(9.5, 8), sharex=True, sharey=True)
    for ax, corruption in zip(axes.flat, corruption_names(results)):
        for model in COLOURS:
            runs = severities(results / model, corruption)
            ap = {s: car_ap(r, AP_KEYS[model]) for s, r in runs.items()}
            if len(ap) == 1:            # this sensor stays clean
                ax.axhline(ap[0], color=COLOURS[model], linewidth=1.2, linestyle=":")
            else:
                ax.plot(list(ap), list(ap.values()), "-o", color=COLOURS[model], markeredgecolor="white",
                        zorder=3 if model == "fusion" else 2)
        ax.set_title(label(corruption).capitalize())
    axes[0, 0].set(ylim=(0, 100), xticks=[0, 1, 3, 5], xticklabels=["clean", "1", "3", "5"])
    for ax in axes[-1]:
        ax.set_xlabel("severity")
    for ax in axes[:, 0]:
        ax.set_ylabel("Car AP, moderate (R40)")
    handles = [plt.Line2D([], [], color=COLOURS[m], marker="o", markeredgecolor="white", label=AP_NAMES[m]) for m in COLOURS]
    handles.append(plt.Line2D([], [], color=INK_2, linestyle=":", linewidth=1.2, label="sensor not affected (clean AP)"))
    fig.legend(handles=handles, loc="outside upper center", ncols=4)
    return fig


def rce_heatmap(results: Path) -> plt.Figure:
    """RCE = (AP_clean - AP_corrupted) / AP_clean per model, corruption and severity."""
    tables = {}
    for model in COLOURS:
        rows = {}
        for corruption in corruption_names(results):
            ap = {s: car_ap(r, AP_KEYS[model]) for s, r in severities(results / model, corruption).items()}
            if len(ap) > 1:
                rows[corruption] = [(ap[0] - v) / ap[0] for s, v in ap.items() if s]
        tables[model] = rows
    blues = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#84b9f3", "#257de0", "#0e3d7e"])
    names = corruption_names(results)
    fig, axes = plt.subplots(1, 3, figsize=(9, 4), sharey=True)
    for ax, (model, rows) in zip(axes, tables.items()):
        values = np.array([rows.get(n, [np.nan] * 3) for n in names])
        ax.set_facecolor("#f4f4f4")
        mesh = ax.pcolormesh(np.clip(values, 0, 1), cmap=blues, vmin=0, vmax=1, edgecolor="white", linewidth=2)
        for (i, j), v in np.ndenumerate(values):
            if not np.isnan(v):
                ax.text(j + 0.5, i + 0.5, f"{round(100 * v)}", ha="center", va="center", color="white" if v > 0.45 else INK)
        for i, name in enumerate(names):
            if name not in rows:
                ax.text(1.5, i + 0.5, "sensor not affected", ha="center", va="center", color=INK_2, fontsize=8)
        ax.set(xticks=[0.5, 1.5, 2.5], xticklabels=["1", "3", "5"], yticks=np.arange(len(names)) + 0.5, yticklabels=[label(n) for n in names],
               xlabel="severity", title=AP_NAMES[model], ylim=(len(names), 0))
        ax.grid(False)
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    bar = fig.colorbar(mesh, ax=axes, shrink=0.7, format=lambda v, _: f"{100 * v:.0f} %")
    bar.set_label("share of clean AP lost (RCE)")
    bar.outline.set_visible(False)
    return fig


def recall_breakdown(results: Path) -> plt.Figure:
    """Recall on clean data by occlusion level and distance."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), sharey=True)
    recalls = {m: read(results / m / "clean.json")["metrics"]["car"]["recall"] for m in COLOURS}
    groups = (("by_occlusion", "By occlusion", {"0": "fully visible", "1": "partly\noccluded", "2": "largely\noccluded"}),
              ("by_distance_m", "By distance", {"0-20": "0–20 m", "20-40": "20–40 m", "40-1000": "over 40 m"}))
    width = 0.27
    for ax, (key, title, names) in zip(axes, groups):
        for k, (model, recall) in enumerate(recalls.items()):
            values = [recall[key][g]["value"] for g in names]
            x = np.arange(len(names)) + (k - 1) * width
            ax.bar(x, values, width * 0.92, color=COLOURS[model], label=NAMES[model])
            for xi, v in zip(x, values):
                ax.text(xi, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, color=INK_2)
        totals = [recalls["fusion"][key][g]["total"] for g in names]
        ax.set_xticks(range(len(names)), [f"{n}\n({t} cars)" for n, t in zip(names.values(), totals)])
        ax.set(title=title, ylim=(0, 1.05))
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Recall, score ≥ 0.3")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=3)
    return fig


def miscalibration(results: Path) -> plt.Figure:
    """Fused AP and match rate against the rotation error of the extrinsic calibration."""
    folder = results / "fusion"
    runs = {0.0: read(folder / "clean.json")}
    runs |= {float(p.stem.split("_")[1].removesuffix("deg")): read(p) for p in sorted(folder.glob("miscalibration_*deg.json"))}
    angles, colour = list(runs), COLOURS["fusion"]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4))
    lidar = car_ap(read(results / "pointpillars" / "clean.json"), "ap_3d")
    panels = ((axes[0], [car_ap(r, "ap_3d") for r in runs.values()], "{:.2f}"),
              (axes[1], [100 * r["fusion"]["monitor"]["match_rate"] for r in runs.values()], "{:.0f} %"))
    for ax, values, form in panels:
        ax.plot(angles, values, "-o", color=colour, markeredgecolor="white")
        for x, v in zip(angles, values):
            ax.annotate(form.format(v), (x, v), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8, color=INK_2)
        ax.set(xlabel="rotation error (°)", xticks=angles)
        ax.margins(x=0.08)
    axes[0].axhline(lidar, color=COLOURS["pointpillars"], linestyle=":", linewidth=1.4)
    axes[0].annotate("LiDAR alone", (2.0, lidar), xytext=(0, -5), textcoords="offset points", ha="right", va="top",
                     fontsize=8, color=INK_2)
    axes[0].set(title="Fused Car 3D AP, moderate (R40)", ylim=(74, 81), ylabel="AP (axis starts at 74)")
    axes[1].set(title="LiDAR–camera match rate", ylim=(0, 100), ylabel="matched LiDAR cars (%)")
    return fig


def runtime_breakdown(results: Path) -> plt.Figure:
    """Mean latency per stage, stacked, with the p95 of the whole frame and the budget."""
    runs = {r["pipeline"]: r for r in map(read, sorted((results / "runtime").glob("*.json")))}
    strengths = {"preprocess": 0.45, "inference": 1.0, "postprocess": 0.7, "overhead": 0.2}
    fig, ax = plt.subplots(figsize=(8.6, 3.1))
    order = ["yolov8s", "pointpillars", "fusion"]
    for row, model in enumerate(reversed(order)):
        left = 0.0
        for stage, ms in runs[model]["stages_ms"].items():
            sensor, _, kind = stage.rpartition("_")
            owner = {"lidar": "pointpillars", "camera": "yolov8s"}.get(sensor, model)
            colour = tint(COLOURS[owner], strengths.get(kind, 1.0))
            ax.barh(row, ms["mean"], left=left, color=colour, edgecolor="white", linewidth=1, height=0.5)
            if ms["mean"] > 3:
                ax.text(left + ms["mean"] / 2, row, f"{ms['mean']:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if strengths.get(kind, 1.0) > 0.6 else INK)
            left += ms["mean"]
        p95 = runs[model]["total_ms"]["p95"]
        ax.plot([p95, p95], [row - 0.32, row + 0.32], color=INK, linewidth=1.6)
        ax.text(p95 + 1, row, f"mean {runs[model]['total_ms']['mean']:.0f}, p95 {p95:.0f} ms", va="center", fontsize=8, color=INK_2)
    budget = runs["fusion"]["budget_ms"]
    ax.axvline(budget, color=INK_2, linestyle="--", linewidth=1.2)
    ax.text(budget - 1, 2.42, f"budget {budget} ms", ha="right", va="center", fontsize=8, color=INK_2)
    ax.set_yticks(range(3), ["Full pipeline\n(both + fusion)", "PointPillars", "YOLOv8s"])
    ax.set(xlim=(0, 106), ylim=(-0.5, 2.6), xlabel="latency per frame (ms)")
    ax.grid(axis="y", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=tint(INK_2, strengths[k])) for k in strengths]
    names = [*strengths, "fusion step", "p95 of the frame"]
    handles += [plt.Rectangle((0, 0), 1, 1, color=COLOURS["fusion"]), plt.Line2D([], [], color=INK, linewidth=1.6)]
    fig.legend(handles, names, loc="outside upper center", ncols=6, columnspacing=1.2, handlelength=1.2)
    return fig


FIGURES: dict[str, Callable[[Path], plt.Figure]] = {
    "ap_vs_severity": ap_vs_severity, "rce_heatmap": rce_heatmap, "recall_breakdown": recall_breakdown,
    "reliability_diagrams": reliability_diagrams, "miscalibration": miscalibration,
    "runtime_breakdown": runtime_breakdown, "monitor_correlation": monitor_correlation}


def main() -> None:
    parser = make_parser(__doc__)
    other = {"architecture": lambda cfg: architecture(), "qualitative_scenes": scenes}
    parser.add_argument("--only", choices=(*FIGURES, *other), help="draw one figure")
    args = parser.parse_args()
    cfg = load_config(args.config)
    logger = setup_logging(cfg, "make_figures")
    out, results = project_path(cfg, "figures"), project_path(cfg, "results")
    plt.rcParams.update(STYLE)
    jobs = {**{name: lambda cfg, draw=draw: draw(results) for name, draw in FIGURES.items()}, **other}
    for name, draw in jobs.items():
        if args.only not in (None, name):
            continue
        if (out / f"{name}.png").exists() and not args.force:
            logger.info("%s exists; skipping (use --force)", name)
            continue
        if name == "qualitative_scenes" and not all(p.exists() for p in (
                project_path(cfg, "kitti_root") / "kitti_infos_val.pkl", project_path(cfg, "predictions"))):
            logger.warning("%s not drawn: it needs the KITTI data and the saved detections", name)
            continue
        fig = draw(cfg)
        for suffix in ("png", "svg"):
            fig.savefig(out / f"{name}.{suffix}", dpi=300)
        plt.close(fig)
        logger.info("wrote %s", out / f"{name}.png")


if __name__ == "__main__":
    main()
