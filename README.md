# Perception Model Evaluation and Reliability Framework

Ayan Ali Saleem, Lecturer in Computer Science, SZABIST Hyderabad

This project tests how accurate, robust, reliable and fast an automotive object detector is, and how
it fails. It uses the public KITTI dataset and three systems:

- **PointPillars** on LiDAR (3D boxes, pretrained on KITTI)
- **YOLOv8s** on camera images (2D boxes, pretrained on COCO, not on KITTI)
- **Late fusion** of both

Each system runs on the same 500 validation frames, on clean data and under simulated fog, snow, low
light, occlusion, sensor damage and calibration errors. I trained no model. The full text is in
[report/report.pdf](report/report.pdf).

![Framework architecture](figures/architecture.png)

*(a) The framework I built. (b) The fusion design I propose for production; I did not implement (b).*

## Headline results

`src/build_report.py` writes this block from the result files.

<!-- results:start -->
| Model | Match rule | AP R40 | Recall | FP / frame |
|:----------------------|-------------:|--------:|--------:|--------:|
| PointPillars (LiDAR) | 3D, IoU 0.7 | 78.71 | 0.73 | 1.72 |
| YOLOv8s (camera) | 2D, IoU 0.5 | 89.43 | 0.89 | 1.19 |
| Late fusion | 3D, IoU 0.7 | 78.95 | 0.74 | 1.97 |

Car results on clean data (500 frames). AP is for the moderate level. Recall and false positives (FP) use the score threshold 0.3 and count every labelled car.


- With 8 of 64 LiDAR beams, PointPillars falls from 78.71 to 33.31 AP.
- Late fusion changes the clean AP by +0.24 (95 % interval −0.56 to +0.56), so it gives no measurable gain.
- The full pipeline needs 46.6 ms per frame on average and 62.7 ms at the 95th percentile.
<!-- results:end -->

![Share of clean AP lost](figures/rce_heatmap.png)

*Share of clean AP lost (in %) for each model, corruption and severity. LiDAR snow mainly shows a reduced
sensor range; the report explains why.*

![Example scenes](figures/qualitative_scenes.png)

*One success and two failures, picked by a fixed rule. Left: camera image. Right: LiDAR from above.*

## Limitations

All corruptions are simulated, the safety zone holds only 68 cars, and the timings come from a laptop, not
from automotive hardware. Section 8 of the report lists all limitations.

## Repository map

| Path | Content |
|:--|:--|
| `configs/default.yaml` | all settings: models, thresholds, severities, seed |
| `splits/` | 500 evaluation frames and 100 separate tuning frames |
| `src/` | all scripts; each has `--help`, `--config` and `--force` |
| `tests/` | tests with known answers |
| `results/` | one JSON file per model and condition |
| `figures/` | figures as PNG and SVG |
| `report/` | `report.md` (text), `report.pdf`, `report.docx`, `tables/` |
| `docs/` | references and the parameters of every corruption |
| `setup/` | installation guide and package versions |

Not included: the KITTI data, model weights and third-party code. [setup/INSTALL.md](setup/INSTALL.md)
explains how to get them.

## Installation

Follow [setup/INSTALL.md](setup/INSTALL.md). It needs Linux, an NVIDIA GPU and conda. On a computer
with ROS, run `unset PYTHONPATH` first.

## Data preparation

Download the KITTI object detection data (left colour images, Velodyne points, calibration, labels)
from the [KITTI website](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d),
which needs a free account. Extract the four zips into one folder. `<source>` must contain
`data_object_image_2/`, `data_object_velodyne/`, `data_object_calib/` and `data_object_label_2/`.

```bash
python src/prepare_kitti.py --source <source>
```

This links the files and does not copy them. The frame lists in `splits/` are already fixed.
`python src/make_splits.py` creates them.

## Running

```bash
bash run_all.sh
```

This runs every step below. Finished steps are skipped. The results are included, so a first run only
rebuilds the report. `bash run_all.sh --force` runs everything again and overwrites the results; this
needs the KITTI data, the model weights and the third-party code.

| Phase | Command | Time |
|:--|:--|:--|
| 3 Clean baselines | `python src/run_lidar.py`, `python src/run_camera.py` (also with `--split tune_slice`), `python src/check_baseline.py`, `python src/compare_class_maps.py` | 2 min |
| 4 Corruptions | `python src/run_sweep.py`, `python src/compare_corruption_choices.py` | 18 min |
| 5 Fusion | `python src/fuse.py`, `python src/fusion_uncertainty.py` | 5 min |
| 6 Reliability | `python src/reliability.py`, `python src/monitors.py` | 11 min |
| 7 Runtime | `python src/profile_runtime.py` | 1 min |
| 8 Figures | `python src/make_figures.py` | 1 min |
| 9 Report | `python src/build_report.py` | under 1 min |

The times come from my log files, rounded up to whole minutes. Hardware: laptop with an NVIDIA RTX 4050
(6 GB), AMD Ryzen 5 8645HS, 22 GB usable RAM, Ubuntu 22.04. I ran the LiDAR and camera sweeps at the
same time (`--sensor lidar` and `--sensor camera` in two terminals). `run_all.sh` runs them one after
the other, so its Phase 4 takes longer.

Run the runtime step alone and on mains power. Its file name contains the power profile of the
computer. The report reads the `performance` files.

## Figures and report

```bash
python src/make_figures.py --force      # draw all figures again
python src/build_report.py              # fill in the numbers, then write PDF, Word and HTML
```

- The charts need only `results/`. The figure with example scenes (`qualitative_scenes`) also needs
  the KITTI data and the saved detections from Phases 3 to 5.
- Edit the text in `report/report.md`. Marks such as `{{pp.clean.ap}}` are replaced by values from the
  result files; `report/tables/numbers_used.md` lists every value with its source.
- The PDF export needs Google Chrome or Chromium.

## Tests

```bash
python -m pytest tests
```

Tests that need the GPU, the KITTI data or the third-party code are skipped if these are missing.

## Data and code licences

My code is released under the [GNU AGPL-3.0](LICENSE). Third-party data, images, models and code are not
covered by it and keep their own licences:

The example images in `figures/` and the report come from the
[KITTI dataset](https://www.cvlibs.net/datasets/kitti/) (CC BY-NC-SA 3.0, non-commercial use).
PointPillars comes from [OpenPCDet](https://github.com/open-mmlab/OpenPCDet), YOLOv8 from
[Ultralytics](https://github.com/ultralytics/ultralytics), and the fog and snow code from
[KITTI-C](https://github.com/thu-ml/3D_Corruptions_AD). Their own licences apply.

The commit ids inside the result files refer to my local development history.
