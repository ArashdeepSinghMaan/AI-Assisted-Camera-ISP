"""RAW frame ingestion for Plain16 Bayer data (e.g. INTEL-TAU / Sony IMX135).

Plain16 stores one sensor sample per little-endian uint16, row-major, with no
header. Validation checks the file size against the declared geometry and
that sample values fit the declared bit depth.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class RawSpec:
    width: int = 3264
    height: int = 2448
    bit_depth: int = 10
    bayer_pattern: str = "GRBG"
    black_level: float = 64.0
    white_level: float = 1023.0


class RawValidationError(ValueError):
    pass


def read_plain16(path: str | Path, spec: RawSpec = RawSpec()) -> np.ndarray:
    path = Path(path)
    expected = spec.width * spec.height * 2
    size = path.stat().st_size
    if size != expected:
        raise RawValidationError(
            f"{path.name}: {size} bytes, expected {expected} for {spec.width}x{spec.height} Plain16"
        )
    raw = np.fromfile(path, dtype="<u2").reshape(spec.height, spec.width)
    validate_raw(raw, spec)
    return raw


def write_plain16(path: str | Path, raw: np.ndarray) -> None:
    if raw.dtype != np.uint16:
        raise TypeError("Plain16 frames must be uint16")
    raw.astype("<u2").tofile(Path(path))


def validate_raw(raw: np.ndarray, spec: RawSpec) -> None:
    if raw.ndim != 2:
        raise RawValidationError(f"RAW must be 2-D, got shape {raw.shape}")
    if raw.shape != (spec.height, spec.width):
        raise RawValidationError(f"shape {raw.shape} != {(spec.height, spec.width)}")
    if raw.dtype != np.uint16:
        raise RawValidationError(f"dtype {raw.dtype} != uint16")
    if raw.shape[0] % 2 or raw.shape[1] % 2:
        raise RawValidationError("Bayer frame dimensions must be even")
    vmax = int(raw.max())
    if vmax > (1 << spec.bit_depth) - 1:
        raise RawValidationError(f"max sample {vmax} exceeds {spec.bit_depth}-bit range")
