"""Sample the fixed evaluation subset and the disjoint tuning slice from KITTI val.

A seeded permutation of the val IDs is cut into [0, n_eval) and [n_eval, n_eval + n_tune),
so the two lists cannot share a frame. Both lists are written in ascending ID order.
"""
from __future__ import annotations

import numpy as np

from common import ROOT, load_config, make_parser, project_path, read_ids, setup_logging


def sample_splits(val_ids: list[str], n_eval: int, n_tune: int, seed: int) -> tuple[list[str], list[str]]:
    """Return (evaluation IDs, tuning IDs), disjoint and reproducible for a given seed."""
    if len(set(val_ids)) != len(val_ids):
        raise ValueError("duplicate frame IDs")
    if n_eval + n_tune > len(val_ids):
        raise ValueError("not enough val frames")
    order = np.random.default_rng(seed).permutation(sorted(val_ids)).tolist()
    return sorted(order[:n_eval]), sorted(order[n_eval:n_eval + n_tune])


def main() -> None:
    args = make_parser(__doc__).parse_args()
    cfg = load_config(args.config)
    logger = setup_logging(cfg, "make_splits")
    val_ids = read_ids(project_path(cfg, "kitti_root") / "ImageSets" / "val.txt")
    evaluation, tuning = sample_splits(
        val_ids, cfg["splits"]["val_subset_size"], cfg["splits"]["tune_slice_size"], cfg["seed"])
    for name, ids in (("val_subset", evaluation), ("tune_slice", tuning)):
        path = ROOT / "splits" / f"{name}.txt"
        if path.exists() and not args.force:
            if read_ids(path) != ids:
                raise RuntimeError(f"{path} differs from the configured split; use --force to replace it")
            logger.info("%s already up to date", path)
        else:
            path.write_text("\n".join(ids) + "\n")
        logger.info("%s: %d frames, first 5: %s", name, len(ids), ids[:5])
    logger.info("overlap: %d frames", len(set(evaluation) & set(tuning)))


if __name__ == "__main__":
    main()
