"""Tests of the number lookup and the text filling of the report."""
from __future__ import annotations

import json

import pytest

from build_report import fill, update_readme
from build_tables import num, pct, tables, values
from common import ROOT, load_config


def test_formatting() -> None:
    assert num(-0.004, 2, sign=True) == "0.00" and num(0.2387, sign=True) == "+0.24" and num(-2.976) == "−2.98"
    assert pct(0.5768) == "58 %" and pct(-0.0082) == "−1 %"


def test_fill() -> None:
    text, used = fill("AP {{a.ap}} {{table:x}} {{a.ap}}", {"a.ap": ("1.00", "f.json")}, {"table:x": "T"})
    assert text == "AP 1.00 T 1.00" and used == ["a.ap"]
    with pytest.raises(KeyError):
        fill("{{missing}}", {}, {})


def test_values_match_result_files() -> None:
    """Each number names its source file; two are compared with the raw JSON."""
    v = values(load_config())
    assert all((ROOT / source).is_file() for _, source in v.values())
    raw = json.loads((ROOT / "results/pointpillars/clean.json").read_text())["metrics"]
    assert v["pp.clean.ap"][0] == f"{raw['ap_3d']['Car']['r40']['moderate']:.2f}"
    assert v["pp.clean.silent"][0] == str(raw["car"]["silent_miss_rate"]["count"])


def test_update_readme(tmp_path) -> None:
    """Only the text between the marks changes, and a second run changes nothing."""
    cfg = load_config()
    numbers = values(cfg)
    blocks = {f"table:{name}": text for name, text in tables(cfg, numbers).items()}
    path = tmp_path / "README.md"
    path.write_text("before\n<!-- results:start -->\nSTALE\n<!-- results:end -->\nafter\n")
    update_readme(path, numbers, blocks)
    first = path.read_text()
    assert first.startswith("before\n") and first.endswith("\nafter\n") and "STALE" not in first
    assert numbers["pp.clean.ap"][0] in first and "{{" not in first
    update_readme(path, numbers, blocks)
    assert path.read_text() == first
