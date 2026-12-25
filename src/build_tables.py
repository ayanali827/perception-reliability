"""Tables and single numbers of the report, read from ``results/**.json``.

``values(cfg)`` maps a short key to a formatted number and the file it comes from, for example
``pp.clean.ap`` -> ("78.71", "results/pointpillars/clean.json"). The report source uses these keys
as ``{{pp.clean.ap}}``; ``src/build_report.py`` fills them in. No result is typed by hand.

Key families (``<model>`` is pp, yolo or fus; ``<condition>`` is the name of the result file):
  <model>.<condition>.{ap,rce,dece,auroc,silent,loose,zone,recall,fp,occ0..2,near,mid,far}
  <model>.<condition>.{temperature,platt}    D-ECE after calibration
  fus.<condition>.{match,camera_only,kept}   kept = AP / clean fused AP
  gain.<condition>, ci.<condition>           fused minus LiDAR-only AP, 95 % bootstrap interval
  alarm.<signal>.<condition>, rho.<signal>   monitor alarm rate, Spearman correlation with AP
  rt.<pipeline>.*, rt2.<pipeline>.*          runtime, main run and repeated run
  sanity.*, alpha.*, tune.*, frame.*         sanity check and tuning-slice comparisons

Output: ``report/tables/*.md``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from common import ROOT, load_config, make_parser, project_path, setup_logging
from figure_style import label

Value = tuple[str, str]          # formatted number, source file
MODELS = {"pp": "pointpillars", "yolo": "yolov8s", "fus": "fusion"}
NAMES = {"pp": "PointPillars (LiDAR)", "yolo": "YOLOv8s (camera)", "fus": "Late fusion"}
NO_CONDITION = {"alpha", "gain_bootstrap"}      # files in results/fusion that are not conditions
TABLES = ROOT / "report" / "tables"
SIGNALS = {"zone_density": "zone density", "points_in_view": "points in view", "brightness": "brightness",
           "contrast": "contrast", "match_rate": "match rate"}


# ---------------------------------------------------------------- formatting

def num(x: float, digits: int = 2, sign: bool = False) -> str:
    """Fixed number of decimals, with a true minus sign and no negative zero."""
    text = f"{x:+.{digits}f}" if sign else f"{x:.{digits}f}"
    if float(text) == 0:
        text = text.lstrip("+-")
    return text.replace("-", "−")


def pct(x: float) -> str:
    """Share as a whole percentage."""
    return num(100 * x, 0) + " %"


def markdown(header: list[str], rows: list[list[str]], caption: str) -> str:
    """Pandoc pipe table: first column left-aligned, the others right-aligned.

    The dashes set the relative column widths: as wide as the longest cell or header word.
    """
    widths = [max(6, *(len(r[i]) for r in rows), *map(len, header[i].split())) + 2 for i in range(len(header))]
    line = lambda cells: "| " + " | ".join(cells) + " |"
    return "\n".join([line(header), "|:" + ":|".join("-" * w for w in widths).replace(":|", "|", 1) + ":|", *map(line, rows), "", f"Table: {caption}", ""])


# ---------------------------------------------------------------- values

def read(path: Path) -> tuple[dict[str, Any], str]:
    """Result file and its path relative to the project."""
    return json.loads(path.read_text()), str(path.relative_to(ROOT))


def condition_values(results: Path) -> dict[str, Value]:
    """Accuracy, recall and reliability of every model and condition."""
    out: dict[str, Value] = {}
    for short, model in MODELS.items():
        key = "ap_2d_iou50" if short == "yolo" else "ap_3d"
        clean = read(results / model / "clean.json")[0]["metrics"][key]["Car"]["r40"]["moderate"]
        for path in sorted((results / model).glob("*.json")):
            if path.stem in NO_CONDITION:
                continue
            data, source = read(path)
            car, ap = data["metrics"]["car"], data["metrics"][key]["Car"]["r40"]["moderate"]
            recall, silent = car["recall"], car["silent_miss_rate"]
            found = {"ap": num(ap), "rce": pct((clean - ap) / clean), "fp": num(car["false_positives_per_frame"]),
                     "recall": num(recall["all"]["value"]), "silent": str(silent["count"]), "zone": str(silent["total"])}
            if car["d_ece"]["value"] is not None:
                found["dece"] = num(car["d_ece"]["value"], 3)
            if car["failure_auroc"] is not None:
                found["auroc"] = num(car["failure_auroc"], 3)
            if "silent_miss_rate_loose" in car:
                found["loose"] = str(car["silent_miss_rate_loose"]["count"])
            for level, r in recall["by_occlusion"].items():
                found[f"occ{level}"] = num(r["value"])
            for name, r in zip(("near", "mid", "far"), recall["by_distance_m"].values()):
                found[name] = num(r["value"])
            if short == "fus":
                monitor = data["fusion"]["monitor"]
                found |= {"match": pct(monitor["match_rate"]), "camera_only": str(monitor["camera_only_cars"]),
                          "kept": pct(ap / clean)}
            out |= {f"{short}.{path.stem}.{k}": (v, source) for k, v in found.items()}
    return out


def other_values(results: Path) -> dict[str, Value]:
    """Calibration, bootstrap, monitors, runtime, sanity check and tuning-slice comparisons."""
    out: dict[str, Value] = {}
    short = {v: k for k, v in MODELS.items()}

    data, source = read(results / "reliability" / "calibration.json")
    for c in data["conditions"]:
        for kind in ("temperature", "platt"):
            out[f"{short[c['model']]}.{c['condition']}.{kind}"] = (num(c[kind]["value"], 3), source)

    data, source = read(results / "fusion" / "gain_bootstrap.json")
    for c in data["conditions"]:
        out[f"gain.{c['condition']}"] = (num(c["gain"], sign=True), source)
        out[f"ci.{c['condition']}"] = (" to ".join(num(x, sign=True) for x in c["ci95"]), source)

    data, source = read(results / "monitors" / "summary.json")
    for signal, s in data["signals"].items():
        out[f"rho.{signal}"] = (num(s["spearman"]), source)
        for c in s["conditions"]:
            out[f"alarm.{signal}.{c['condition']}"] = (pct(c["alarm_rate"]), source)
    worst = max(c["alarm_rate"] for s in data["signals"].values() for c in s["conditions"]
                if c["condition"] == "occlusion_patch_s5")
    out["alarm.max.occlusion_patch_s5"] = (pct(worst), source)

    for prefix, folder in (("rt", results / "runtime"), ("rt2", results / "runtime" / "repeat")):
        for name, model in MODELS.items():
            data, source = read(folder / f"{model}_performance.json")
            total, memory = data["total_ms"], data["memory_mb"]
            found = {"mean": num(total["mean"], 1), "p50": num(total["p50"], 1), "p95": num(total["p95"], 1),
                     "max": num(max(data["frame_totals_ms"]), 1), "fps": num(data["fps"], 1),
                     "over": num(100 * data["share_over_budget"], 1) + " %", "memory": num(memory["peak_allocated"], 0),
                     "reserved": num(memory["peak_reserved"], 0), "params": num(data["parameters"] / 1e6, 1),
                     "checkpoint": num(data["checkpoint_mb"], 1), "gpu": data["system"]["gpu"],
                     "cpu": data["system"]["cpu"].split(" w/")[0], "gpu_memory": num(data["system"]["gpu_memory_mb"], 0)}
            for stage, t in data["stages_ms"].items():
                found |= {f"{stage}.{k}": num(t[k], 1) for k in ("mean", "p50", "p95")}
            out |= {f"{prefix}.{name}.{k}": (v, source) for k, v in found.items()}

    data, source = read(results / "sanity" / "pointpillars_vs_published.json")
    low, high = data["bootstrap"]["ci95"]["r11"]
    out |= {"sanity.published": (num(data["published_r11_full_val"]), source), "sanity.r11": (num(data["measured"]["r11"]), source),
            "sanity.ci": (f"{num(low)} to {num(high)}", source)}

    data, source = read(results / "fusion" / "alpha.json")
    aps = [c["ap_3d_moderate_r40"] for c in data["candidates"]]
    out |= {"alpha.value": (num(data["alpha"], 1), source), "alpha.spread": (num(max(aps) - min(aps)), source)}

    clean, source = read(results / "tune" / "pointpillars" / "clean.json")
    out["tune.clean"] = (num(clean["metrics"]["ap_3d"]["Car"]["r40"]["moderate"]), source)
    data, source = read(results / "tune" / "pointpillars" / "corruption_choices.json")
    for name, v in data["variants"].items():
        out[f"tune.{name}"] = (num(v["ap_3d"]["Car"]["r40"]["moderate"]), source)
    data, source = read(results / "tune" / "yolov8s" / "class_map_comparison.json")
    for name, v in data["variants"].items():
        out[f"tune.{name}"] = (num(v["ap_2d_iou50"]["Car"]["r40"]["moderate"]), source)

    data, source = read(results / "qualitative" / "frames.json")
    for scene, s in data["scenes"].items():
        out |= {f"frame.{scene}.{k}": (str(v), source) for k, v in s.items()}
    return out


def values(cfg: dict[str, Any]) -> dict[str, Value]:
    """All numbers the report may use, by key."""
    results = project_path(cfg, "results")
    return condition_values(results) | other_values(results)


# ---------------------------------------------------------------- tables

def tables(cfg: dict[str, Any], v: dict[str, Value]) -> dict[str, str]:
    """Markdown tables by file name. A combination that was not run shows as a dash."""
    get = lambda key: v[key][0] if key in v else "–"
    corruptions = cfg["corruptions"]
    severities, worst = corruptions["severities"], max(corruptions["severities"])
    names = list(dict.fromkeys(corruptions["lidar"] + corruptions["camera"]))
    out = {}

    rows = [[NAMES[m], "2D, IoU 0.5" if m == "yolo" else "3D, IoU 0.7"] + [get(f"{m}.clean.{k}") for k in ("ap", "recall", "fp")]
            for m in MODELS]
    out["clean"] = markdown(["Model", "Match rule", "AP R40", "Recall", "FP / frame"], rows,
                            "Table 3: Car results on clean data (500 frames). AP is for the moderate level. Recall and false "
                            "positives (FP) use the score threshold 0.3 and count every labelled car.")

    cases = ["clean", *(f"{n}_s{worst}" for n in names), *(f"miscalibration_{a}deg" for a in cfg["fusion"]["extrinsic_rotation_deg"]),
             "camera_black"]
    rows = [[label(c), get(f"fus.{c}.ap"), get(f"gain.{c}"), get(f"ci.{c}"), get(f"fus.{c}.match")] for c in cases]
    out["fusion"] = markdown(["Condition", "Fused 3D AP", "Gain over LiDAR", "95 % interval", "Match rate"], rows,
                             "Table 4: Late fusion at the highest severity, with calibration errors and with a black camera. The "
                             "interval comes from 200 bootstrap resamples of the frames; it was not computed for the black camera.")

    rows = [[NAMES[m], *(get(f"{m}.clean.{k}") for k in ("dece", "temperature", "platt", "auroc")),
             f"{get(f'{m}.clean.silent')} / {get(f'{m}.clean.zone')}",
             f"{get(f'{m}.clean.loose')} / {get(f'{m}.clean.zone')}" if f"{m}.clean.loose" in v else "–"] for m in MODELS]
    out["reliability"] = markdown(["Model", "D-ECE", "after temperature", "after Platt", "AUROC", "Silent misses", "at 3D IoU 0.5"],
                                  rows, "Table 5: Reliability on clean data. Silent misses count cars in the safety zone.")

    cases = [f"{n}_s{worst}" for n in names] + [f"miscalibration_{max(cfg['fusion']['extrinsic_rotation_deg'])}deg", "camera_black"]
    alarm = lambda s, c: get(f"alarm.{s}.{'black' if c == 'camera_black' and s in ('brightness', 'contrast') else c}")
    rows = [[label(c), *(alarm(s, c) for s in SIGNALS)] for c in ["clean", *cases]]
    out["monitors"] = markdown(["Condition", *SIGNALS.values()], rows,
                               "Table 8: Share of frames that raise an alarm, per monitor signal. The clean row is the false-alarm "
                               "rate. A dash means that the sensor of this signal is not affected.")

    rows = [[{"pp": "PointPillars", "yolo": "YOLOv8s", "fus": "Full pipeline"}[m],
             *(get(f"rt.{m}.{k}") for k in ("mean", "p50", "p95", "max", "fps", "memory", "params"))] for m in MODELS]
    out["runtime"] = markdown(["Pipeline", "Mean (ms)", "p50 (ms)", "p95 (ms)", "Slowest (ms)", "FPS", "GPU memory (MB)",
                               "Parameters (M)"], rows,
                              "Table 6: Latency and peak allocated GPU memory, 200 frames, batch size 1.")

    rows = []
    for m in ("pp", "yolo"):
        for c in ["clean", *(f"{n}_s{s}" for n in names for s in severities)]:
            if f"{m}.{c}.ap" in v:
                rows.append([f"{NAMES[m].split()[0]}, {label(c)}", *(get(f"{m}.{c}.{k}") for k in ("ap", "rce", "recall", "fp", "dece", "platt", "auroc", "silent"))])
    out["full_sweep"] = markdown(["Model, condition", "AP", "RCE", "Recall", "FP / frame", "D-ECE", "Platt", "AUROC", "Silent"], rows,
                                 "Table B1: Single-sensor results. AP is 3D for PointPillars and 2D for YOLOv8s. Silent = missed "
                                 "cars out of 68 in the safety zone.")
    cases = ["clean", *(f"{n}_s{s}" for n in names for s in severities),
             *(f"miscalibration_{a}deg" for a in cfg["fusion"]["extrinsic_rotation_deg"]), "camera_black"]
    rows = [[label(c), *(get(f"fus.{c}.{k}") for k in ("ap", "kept", "recall", "fp", "dece", "platt", "auroc", "silent", "match"))]
            for c in cases]
    out["full_fusion"] = markdown(["Condition", "3D AP", "Share of clean", "Recall", "FP / frame", "D-ECE", "Platt", "AUROC", "Silent",
                                   "Match rate"], rows, "Table B2: Late-fusion results. Share of clean = AP / clean fused AP.")
    return out


def main() -> None:
    args = make_parser("Write the report tables to report/tables/ from the result files.").parse_args()
    cfg = load_config(args.config)
    log = setup_logging(cfg, "build_tables")
    TABLES.mkdir(parents=True, exist_ok=True)
    for name, text in tables(cfg, values(cfg)).items():
        (TABLES / f"{name}.md").write_text(text)
        log.info("wrote %s", (TABLES / f"{name}.md").relative_to(ROOT))


if __name__ == "__main__":
    main()
