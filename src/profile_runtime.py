"""Latency per stage, throughput and memory of PointPillars, YOLOv8s and the fusion pipeline.

One frame at a time (batch size 1), as in a car. ``torch.cuda.synchronize()`` runs before every
clock reading, so GPU work is charged to the stage that started it. Scans, images and
calibrations are in main memory before the clock starts: sensor and disk delays are excluded.

Stages
  PointPillars  preprocess: field-of-view crop, voxels on the CPU, copy to the GPU
                inference: network; postprocess: NMS and conversion to the rect frame
  YOLOv8s       preprocess: resize, copy to the GPU; inference: network
                postprocess: NMS, class mapping and second NMS; overhead: rest of the library call
  fusion        all of the above one after the other on the same GPU, then projection,
                Hungarian matching and scoring

total = wall-clock time of the whole frame; FPS = 1000 / mean total (ms).
Each pipeline runs in its own process, so the peak memory belongs to it alone. The speed
depends on the power mode of the machine, which is therefore part of the file name:
``results/runtime/<pipeline>_<power profile>.json``.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from collections.abc import Callable
from datetime import datetime, timezone
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import cv2
import numpy as np

import run_camera
import run_lidar
from common import ROOT, load_config, make_parser, project_path, read_ids, setup_logging
from evaluate import git_state
from fuse import MODEL as FUSION
from fuse import fuse_detections
from kitti_utils import Calibration, Label, load_points, parse_labels

Stages = dict[str, float]       # stage name -> milliseconds


def clock() -> float:
    """Time in ms, read after all GPU work is finished."""
    import torch

    torch.cuda.synchronize()
    return time.perf_counter() * 1000


# ---------------------------------------------------------------- pipelines

class LidarPipeline:
    """PointPillars on scans held in memory."""

    def __init__(self, cfg: dict[str, Any], ids: list[str]) -> None:
        train = project_path(cfg, "kitti_root") / "training"
        self.model, self.data, self.classes = run_lidar.load_model_and_data(cfg, ids, train / "velodyne")
        scans = {i: load_points(train / "velodyne" / f"{i}.bin") for i in ids}
        calibs = {i: self.data.get_calib(i) for i in ids}
        self.data.get_lidar, self.data.get_calib = scans.__getitem__, calibs.__getitem__
        self.parameters = sum(p.numel() for p in self.model.parameters())
        self.checkpoint = project_path(cfg, "pointpillars_ckpt")

    def __call__(self, index: int) -> tuple[Stages, list[Label]]:
        from pcdet.models import load_data_to_gpu

        t0 = clock()
        batch = self.data.collate_batch([self.data[index]])
        load_data_to_gpu(batch)
        t1 = clock()
        for module in self.model.module_list:
            batch = module(batch)
        t2 = clock()
        predictions, _ = self.model.post_processing(batch)
        (found,) = self.data.generate_prediction_dicts(batch, predictions, self.classes)
        labels = [Label(str(found["name"][k]), -1, -1, found["alpha"][k], found["bbox"][k],
                        found["dimensions"][k][[1, 2, 0]], found["location"][k], found["rotation_y"][k],
                        float(found["score"][k])) for k in range(len(found["score"]))]
        t3 = clock()
        return {"preprocess": t1 - t0, "inference": t2 - t1, "postprocess": t3 - t2}, labels


class CameraPipeline:
    """YOLOv8 on decoded images held in memory. Ultralytics times its own stages, also with
    ``torch.cuda.synchronize()``."""

    def __init__(self, cfg: dict[str, Any], ids: list[str]) -> None:
        camera = self.camera = cfg["models"]["camera"]
        folder = project_path(cfg, "kitti_root") / "training" / "image_2"
        self.images = [cv2.imread(str(folder / f"{i}.png")) for i in ids]
        self.model = run_camera.load_model(cfg)
        self.names = self.model.names
        self.options = {"imgsz": camera["imgsz"], "conf": camera["conf_threshold"], "iou": camera["nms_iou"],
                        "classes": [i for i, n in self.names.items() if n in camera["class_map"]], "device": 0,
                        "verbose": False}
        self.parameters = sum(p.numel() for p in self.model.model.parameters())
        self.checkpoint = project_path(cfg, "yolo_weights_dir") / camera["weights"]

    def __call__(self, index: int) -> tuple[Stages, list[Label]]:
        t0 = clock()
        (result,) = self.model.predict(self.images[index], **self.options)
        t1 = clock()
        labels = parse_labels(run_camera.to_kitti_lines(result.boxes, self.names, self.camera["class_map"],
                                                        self.camera["nms_iou"]))
        t2 = clock()
        speed = result.speed
        return {"preprocess": speed["preprocess"], "inference": speed["inference"],
                "postprocess": speed["postprocess"] + t2 - t1, "overhead": t1 - t0 - sum(speed.values())}, labels


class FusionPipeline:
    """Both detectors one after the other, then late fusion."""

    def __init__(self, cfg: dict[str, Any], ids: list[str]) -> None:
        train = project_path(cfg, "kitti_root") / "training"
        self.lidar, self.camera = LidarPipeline(cfg, ids), CameraPipeline(cfg, ids)
        self.calibs = [Calibration.from_file(train / "calib" / f"{i}.txt") for i in ids]
        alpha = json.loads((project_path(cfg, "results") / FUSION / "alpha.json").read_text())["alpha"]
        self.options = {"alpha": alpha, "min_iou": cfg["fusion"]["match_iou_2d"],
                        "threshold": cfg["evaluation"]["deployed_score_threshold"]}
        self.parameters = self.lidar.parameters + self.camera.parameters

    def __call__(self, index: int) -> tuple[Stages, np.ndarray]:
        lidar_ms, lidar = self.lidar(index)
        camera_ms, camera = self.camera(index)
        t0, calib = clock(), self.calibs[index]
        fused = fuse_detections(lidar, camera, calib, calib, self.camera.images[index].shape[:2], **self.options)
        return {**{f"lidar_{k}": v for k, v in lidar_ms.items()}, **{f"camera_{k}": v for k, v in camera_ms.items()},
                "fusion": clock() - t0}, fused.scores


PIPELINES: dict[str, Callable[[dict[str, Any], list[str]], Any]] = {
    "lidar": LidarPipeline, "camera": CameraPipeline, FUSION: FusionPipeline}


# ---------------------------------------------------------------- measurement

def statistics(ms: np.ndarray) -> dict[str, float]:
    """Mean, median (p50) and 95th percentile (p95) in ms."""
    return {"mean": float(ms.mean()), "p50": float(np.percentile(ms, 50)), "p95": float(np.percentile(ms, 95))}


def summarise(frames: list[Stages], totals: list[float], budget_ms: float) -> dict[str, Any]:
    """Statistics per stage and for the total, FPS and comparison with the budget."""
    total = np.array(totals)
    return {"stages_ms": {k: statistics(np.array([f[k] for f in frames])) for k in frames[0]},
            "total_ms": statistics(total), "fps": float(1000 / total.mean()),
            "budget_ms": budget_ms, "p95_within_budget": bool(np.percentile(total, 95) <= budget_ms),
            "share_over_budget": float((total > budget_ms).mean())}


def system_state() -> dict[str, Any]:
    """Hardware, software and power mode."""
    import torch

    def first_line(*command: str) -> str | None:
        if shutil.which(command[0]) is None:
            return None
        return subprocess.run(command, capture_output=True, text=True).stdout.strip().split("\n")[0] or None

    cpu = next(x.split(":", 1)[1].strip() for x in Path("/proc/cpuinfo").read_text().splitlines() if x.startswith("model name"))
    mains = [p.read_text().strip() for p in Path("/sys/class/power_supply").glob("A*/online")]
    return {"gpu": torch.cuda.get_device_name(0), "gpu_memory_mb": torch.cuda.get_device_properties(0).total_memory / 2**20,
            "driver": first_line("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"),
            "cpu": cpu, "cpu_threads": os.cpu_count(), "torch": torch.__version__, "cuda": torch.version.cuda,
            "power_profile": first_line("powerprofilesctl", "get"), "plugged_in": "1" in mains if mains else None}


def gpu_state() -> dict[str, str]:
    """Clock speed, temperature and power draw right after the timed frames."""
    fields = ("clocks.sm", "temperature.gpu", "power.draw", "pstate")
    text = subprocess.run(["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader"],
                          capture_output=True, text=True, check=True).stdout
    return dict(zip(fields, (x.strip() for x in text.split(","))))


def profile(name: str, cfg: dict[str, Any], ids: list[str]) -> dict[str, Any]:
    """Run warm-up and timed frames of one pipeline."""
    import torch

    pipeline = PIPELINES[name](cfg, ids)
    warmup, frames, totals = cfg["runtime"]["warmup_frames"], [], []
    with torch.no_grad():
        for index in range(len(ids)):
            if index == warmup:
                torch.cuda.reset_peak_memory_stats()
            start = clock()
            stages, _ = pipeline(index)
            total = clock() - start
            if index >= warmup:
                frames.append(stages)
                totals.append(total)
    parts = [pipeline.lidar, pipeline.camera] if name == FUSION else [pipeline]
    return {**summarise(frames, totals, cfg["runtime"]["frame_budget_ms"]),
            "memory_mb": {"peak_allocated": torch.cuda.max_memory_allocated() / 2**20,
                          "peak_reserved": torch.cuda.max_memory_reserved() / 2**20},
            "parameters": pipeline.parameters, "checkpoint_mb": sum(p.checkpoint.stat().st_size for p in parts) / 1e6,
            "gpu_after": gpu_state(), "frame_totals_ms": totals, "system": system_state()}


def main() -> None:
    args = make_parser(__doc__).parse_args()
    cfg = load_config(args.config)
    logger = setup_logging(cfg, "profile_runtime")
    runtime = cfg["runtime"]
    ids = read_ids(ROOT / "splits" / "val_subset.txt")[:runtime["warmup_frames"] + runtime["timed_frames"]]
    mode = subprocess.run(["powerprofilesctl", "get"], capture_output=True, text=True).stdout.strip() if shutil.which(
        "powerprofilesctl") else "unknown"
    labels = {"lidar": cfg["models"]["lidar"], "camera": run_camera.model_name(cfg), FUSION: FUSION}
    folder = project_path(cfg, "results") / "runtime"
    folder.mkdir(parents=True, exist_ok=True)
    for name, label in labels.items():
        out = folder / f"{label}_{mode}.json"
        if out.exists() and not args.force:
            logger.info("%s exists; skipping (use --force)", out.name)
            continue
        with get_context("spawn").Pool(1) as pool:
            measured = pool.apply(profile, (name, cfg, ids))
        out.write_text(json.dumps({
            "pipeline": label, "batch_size": 1, "warmup_frames": runtime["warmup_frames"],
            "timed_frames": len(ids) - runtime["warmup_frames"], **measured, "git": git_state(),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}, indent=2, allow_nan=False) + "\n")
        logger.info("%s: total %s ms, %.1f FPS, %s", label, measured["total_ms"], measured["fps"], measured["memory_mb"])


if __name__ == "__main__":
    main()
