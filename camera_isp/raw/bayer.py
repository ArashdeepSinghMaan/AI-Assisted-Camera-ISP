"""Bayer CFA geometry helpers."""
from __future__ import annotations

import numpy as np

PATTERNS = ("RGGB", "BGGR", "GRBG", "GBRG")
_IDX = {"R": 0, "G": 1, "B": 2}


def cfa_offsets(pattern: str) -> dict[str, list[tuple[int, int]]]:
    """Return {'R': [(dy,dx)], 'G': [(dy,dx),(dy,dx)], 'B': [(dy,dx)]} within a 2x2 tile."""
    pattern = pattern.upper()
    if pattern not in PATTERNS:
        raise ValueError(f"unknown Bayer pattern {pattern}")
    out: dict[str, list[tuple[int, int]]] = {"R": [], "G": [], "B": []}
    for i, ch in enumerate(pattern):
        out[ch].append((i // 2, i % 2))
    return out


def cfa_masks(shape: tuple[int, int], pattern: str) -> np.ndarray:
    """Boolean masks of shape (3, H, W) for R, G, B sample sites."""
    h, w = shape
    masks = np.zeros((3, h, w), dtype=bool)
    for ch, offs in cfa_offsets(pattern).items():
        for dy, dx in offs:
            masks[_IDX[ch], dy::2, dx::2] = True
    return masks


def cfa_index_map(shape: tuple[int, int], pattern: str) -> np.ndarray:
    """(H, W) int8 map: 0=R, 1=G, 2=B at each site."""
    return np.argmax(cfa_masks(shape, pattern), axis=0).astype(np.int8)


def split_planes(raw: np.ndarray) -> np.ndarray:
    """Split into 4 half-resolution planes in tile order (0,0),(0,1),(1,0),(1,1)."""
    return np.stack([raw[0::2, 0::2], raw[0::2, 1::2], raw[1::2, 0::2], raw[1::2, 1::2]])


def merge_planes(planes: np.ndarray) -> np.ndarray:
    _, h, w = planes.shape
    out = np.empty((2 * h, 2 * w), dtype=planes.dtype)
    out[0::2, 0::2], out[0::2, 1::2] = planes[0], planes[1]
    out[1::2, 0::2], out[1::2, 1::2] = planes[2], planes[3]
    return out


def mosaic(rgb: np.ndarray, pattern: str) -> np.ndarray:
    """Sample a full RGB image through a Bayer CFA -> single-channel mosaic."""
    masks = cfa_masks(rgb.shape[:2], pattern)
    out = np.zeros(rgb.shape[:2], dtype=rgb.dtype)
    for c in range(3):
        out[masks[c]] = rgb[..., c][masks[c]]
    return out


def per_site_gain(shape: tuple[int, int], pattern: str, gains_rgb) -> np.ndarray:
    """Expand an (R,G,B) gain triple to a full-resolution per-site gain map."""
    idx = cfa_index_map(shape, pattern)
    return np.asarray(gains_rgb, dtype=np.float32)[idx]
