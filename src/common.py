"""Shared helpers: config loading, the standard command line, logging and frame lists."""
from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

ROOT: Path = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG: Path = ROOT / "configs" / "default.yaml"


def load_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Read the central YAML configuration."""
    return yaml.safe_load(Path(path).read_text())


def project_path(cfg: dict[str, Any], key: str) -> Path:
    """Resolve ``cfg['paths'][key]`` against the project root (absolute paths are kept)."""
    return ROOT / cfg["paths"][key]


def make_parser(description: str) -> argparse.ArgumentParser:
    """Argument parser with the ``--config`` and ``--force`` options every script has."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="YAML configuration file")
    parser.add_argument("--force", action="store_true", help="re-run even if the output exists")
    return parser


def setup_logging(cfg: dict[str, Any], script: str) -> logging.Logger:
    """Log to the console and to ``logs/<script>_<timestamp>.log``."""
    log_dir = project_path(cfg, "logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    logger = logging.getLogger(script)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    for handler in (logging.StreamHandler(sys.stdout),
                    logging.FileHandler(log_dir / f"{script}_{stamp}.log")):
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(handler)
    return logger


def read_ids(path: Path) -> list[str]:
    """Read one KITTI frame ID (six digits) per line."""
    return path.read_text().split()
