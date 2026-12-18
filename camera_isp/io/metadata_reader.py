"""Readers for the per-frame side files used by INTEL-TAU style datasets.

* ``.meta`` – free-form ``key: value`` / ``key = value`` lines (exposure, gain…)
* ``.wp``   – camera-RGB white point (3 floats, any whitespace/commas)
* ``.ccm``  – 3x3 colour correction matrix (9 floats, row-major)

The parsers are deliberately tolerant: the real INTEL-TAU files may differ in
punctuation, so only the numeric content is relied on for .wp/.ccm.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

_NUM = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def _numbers(text: str) -> list[float]:
    return [float(x) for x in _NUM.findall(text)]


def read_white_point(path: str | Path) -> np.ndarray:
    vals = _numbers(Path(path).read_text())
    if len(vals) < 3:
        raise ValueError(f"{path}: expected 3 values, got {len(vals)}")
    wp = np.asarray(vals[:3], dtype=np.float64)
    return wp / wp[1]  # normalise to G = 1


def read_ccm(path: str | Path) -> np.ndarray:
    vals = _numbers(Path(path).read_text())
    if len(vals) < 9:
        raise ValueError(f"{path}: expected 9 values, got {len(vals)}")
    return np.asarray(vals[:9], dtype=np.float64).reshape(3, 3)


def read_meta(path: str | Path) -> dict[str, object]:
    meta: dict[str, object] = {}
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r"([^:=]+)[:=](.*)", line)
        if not m:
            continue
        key, val = m.group(1).strip(), m.group(2).strip()
        nums = _numbers(val)
        if len(nums) == 1 and _NUM.fullmatch(val):
            meta[key] = nums[0]
        else:
            meta[key] = val
    return meta


def write_white_point(path: str | Path, wp: np.ndarray) -> None:
    Path(path).write_text(" ".join(f"{v:.6f}" for v in wp) + "\n")


def write_ccm(path: str | Path, ccm: np.ndarray) -> None:
    Path(path).write_text(
        "\n".join(" ".join(f"{v:.6f}" for v in row) for row in ccm) + "\n"
    )


def write_meta(path: str | Path, meta: dict[str, object]) -> None:
    Path(path).write_text("".join(f"{k}: {v}\n" for k, v in meta.items()))
