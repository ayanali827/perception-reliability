"""Link extracted KITTI data into the OpenPCDet layout and create the val info file.

The source files are linked, never copied or modified. Only the val info file is made:
this project evaluates pretrained models, so train infos, test infos and the ground-truth
database that OpenPCDet's ``create_kitti_infos`` also builds (for training) are not needed.
"""
from __future__ import annotations

import contextlib
import os
import pickle
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import yaml

from common import load_config, make_parser, project_path, read_ids, setup_logging

PARTS: tuple[str, ...] = ("image_2", "velodyne", "calib", "label_2")


def link(target: Path, link_path: Path) -> None:
    """Create a relative symlink; accept an existing link only if it has the same target."""
    if link_path.is_symlink():
        if link_path.resolve() != target.resolve():
            raise RuntimeError(f"{link_path} already points to {link_path.resolve()}")
        return
    if link_path.exists():
        raise RuntimeError(f"{link_path} exists and is not a symlink")
    link_path.parent.mkdir(parents=True, exist_ok=True)
    link_path.symlink_to(os.path.relpath(target, link_path.parent))


def link_dataset(source: Path, kitti_root: Path, openpcdet: Path) -> None:
    """Link the four training folders, copy ImageSets and link OpenPCDet to our data root."""
    for part in PARTS:
        folder = source / f"data_object_{part}" / "training" / part
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        link(folder, kitti_root / "training" / part)
    pcdet_kitti = openpcdet / "data" / "kitti"
    if not pcdet_kitti.is_symlink():
        shipped = pcdet_kitti.with_name("kitti_shipped")
        if not shipped.exists():
            pcdet_kitti.rename(shipped)  # keep the files shipped with OpenPCDet
        (kitti_root / "ImageSets").mkdir(exist_ok=True)
        for name in ("train.txt", "val.txt"):
            shutil.copyfile(shipped / "ImageSets" / name, kitti_root / "ImageSets" / name)
    link(kitti_root, pcdet_kitti)


def infos_for_ids(args: tuple[str, str, list[str]]) -> list[dict[str, Any]]:
    """Worker: run OpenPCDet's own ``get_infos`` on a chunk of val frames."""
    from easydict import EasyDict
    from pcdet.datasets.kitti.kitti_dataset import KittiDataset

    dataset_cfg_path, kitti_root, ids = args
    dataset_cfg = EasyDict(yaml.safe_load(Path(dataset_cfg_path).read_text()))
    with open(os.devnull, "w") as null, contextlib.redirect_stdout(null):
        dataset = KittiDataset(dataset_cfg=dataset_cfg, class_names=["Car", "Pedestrian", "Cyclist"],
                               root_path=Path(kitti_root), training=False)
        dataset.set_split("val")
        return dataset.get_infos(num_workers=1, sample_id_list=ids)


def main() -> None:
    parser = make_parser(__doc__)
    parser.add_argument("--source", type=Path, required=True,
                        help="folder containing data_object_{image_2,velodyne,calib,label_2}")
    parser.add_argument("--workers", type=int, default=6, help="parallel processes")
    args = parser.parse_args()
    cfg = load_config(args.config)
    logger = setup_logging(cfg, "prepare_kitti")
    kitti_root, openpcdet = project_path(cfg, "kitti_root"), project_path(cfg, "openpcdet")

    link_dataset(args.source.resolve(), kitti_root, openpcdet)
    counts = {n: len(read_ids(kitti_root / "ImageSets" / f"{n}.txt")) for n in ("train", "val")}
    logger.info("dataset linked; official split sizes: %s", counts)

    out = kitti_root / "kitti_infos_val.pkl"
    if out.exists() and not args.force:
        logger.info("%s exists; skipping (use --force)", out)
        return
    ids = read_ids(kitti_root / "ImageSets" / "val.txt")
    dataset_cfg = openpcdet / "tools" / "cfgs" / "dataset_configs" / "kitti_dataset.yaml"
    jobs = [(str(dataset_cfg), str(kitti_root), ids[i::args.workers]) for i in range(args.workers)]
    with ProcessPoolExecutor(args.workers) as pool:
        infos = [info for chunk in pool.map(infos_for_ids, jobs) for info in chunk]
    infos.sort(key=lambda info: info["point_cloud"]["lidar_idx"])
    if [i["point_cloud"]["lidar_idx"] for i in infos] != sorted(ids):
        raise RuntimeError("info file does not cover the val split exactly")
    with open(out, "wb") as f:
        pickle.dump(infos, f)
    logger.info("wrote %s (%d frames)", out, len(infos))


if __name__ == "__main__":
    main()
