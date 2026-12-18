"""5.5 CFA interpolation: bilinear, Malvar-He-Cutler (2004), OpenCV variants."""
from __future__ import annotations

import cv2
import numpy as np

from camera_isp.raw.bayer import cfa_masks, cfa_offsets


def _conv(img: np.ndarray, k: np.ndarray) -> np.ndarray:
    return cv2.filter2D(img, -1, k.astype(np.float32), borderType=cv2.BORDER_REFLECT_101)


def demosaic_bilinear(cfa: np.ndarray, pattern: str) -> np.ndarray:
    cfa = cfa.astype(np.float32)
    m = cfa_masks(cfa.shape, pattern)
    k_g = np.array([[0, 1, 0], [1, 4, 1], [0, 1, 0]], np.float32) / 4
    k_rb = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], np.float32) / 4
    r = _conv(cfa * m[0], k_rb)
    g = _conv(cfa * m[1], k_g)
    b = _conv(cfa * m[2], k_rb)
    return np.dstack([r, g, b])


# Malvar-He-Cutler 5x5 gradient-corrected kernels (all /8)
_G_AT_RB = np.array([[0, 0, -1, 0, 0], [0, 0, 2, 0, 0], [-1, 2, 4, 2, -1],
                     [0, 0, 2, 0, 0], [0, 0, -1, 0, 0]], np.float32) / 8
_HORIZ = np.array([[0, 0, 0.5, 0, 0], [0, -1, 0, -1, 0], [-1, 4, 5, 4, -1],
                   [0, -1, 0, -1, 0], [0, 0, 0.5, 0, 0]], np.float32) / 8   # same-row neighbours
_VERT = _HORIZ.T.copy()                                                      # same-column neighbours
_DIAG = np.array([[0, 0, -1.5, 0, 0], [0, 2, 0, 2, 0], [-1.5, 0, 6, 0, -1.5],
                  [0, 2, 0, 2, 0], [0, 0, -1.5, 0, 0]], np.float32) / 8     # R at B / B at R


def demosaic_malvar(cfa: np.ndarray, pattern: str) -> np.ndarray:
    cfa = cfa.astype(np.float32)
    h, w = cfa.shape
    offs = cfa_offsets(pattern)
    (ry, rx), (by, bx) = offs["R"][0], offs["B"][0]
    m = cfa_masks(cfa.shape, pattern)
    rows = np.arange(h)[:, None] % 2
    cols = np.arange(w)[None, :] % 2
    g_in_r_row = m[1] & (rows == ry)   # green sites sharing a row with red
    g_in_b_row = m[1] & (rows == by)

    gr = _conv(cfa, _G_AT_RB)
    hz = _conv(cfa, _HORIZ)
    vt = _conv(cfa, _VERT)
    dg = _conv(cfa, _DIAG)

    R = np.where(m[0], cfa, 0)
    R = np.where(g_in_r_row, hz, R)
    R = np.where(g_in_b_row, vt, R)
    R = np.where(m[2], dg, R)

    B = np.where(m[2], cfa, 0)
    B = np.where(g_in_b_row, hz, B)
    B = np.where(g_in_r_row, vt, B)
    B = np.where(m[0], dg, B)

    G = np.where(m[1], cfa, gr)
    return np.dstack([R, G, B]).astype(np.float32)


# OpenCV names Bayer codes after the 2x2 block starting at (1,1); the mapping
# below was verified against ground truth in tests/test_demosaic.py.
_CV_CODE = {
    "RGGB": "BayerBG", "BGGR": "BayerRG", "GRBG": "BayerGB", "GBRG": "BayerGR",
}


def demosaic_opencv(cfa: np.ndarray, pattern: str, variant: str = "") -> np.ndarray:
    """variant: '' (bilinear), 'EA' (edge-aware), 'VNG' (8-bit only)."""
    name = _CV_CODE[pattern.upper()]
    code = getattr(cv2, f"COLOR_{name}2RGB" + (f"_{variant}" if variant else ""))
    if variant == "VNG":
        x8 = np.clip(cfa * 255.0 + 0.5, 0, 255).astype(np.uint8)
        return cv2.cvtColor(x8, code).astype(np.float32) / 255.0
    scale = 65535.0
    x16 = np.clip(cfa * scale / 4 + 0.5, 0, 65535).astype(np.uint16)  # headroom for gains >1
    return cv2.cvtColor(x16, code).astype(np.float32) * 4 / scale


METHODS = {
    "bilinear": demosaic_bilinear,
    "malvar": demosaic_malvar,
    "opencv": lambda c, p: demosaic_opencv(c, p, ""),
    "opencv_ea": lambda c, p: demosaic_opencv(c, p, "EA"),
    "opencv_vng": lambda c, p: demosaic_opencv(c, p, "VNG"),
}


def demosaic(cfa: np.ndarray, pattern: str, method: str = "malvar") -> np.ndarray:
    return METHODS[method](cfa, pattern)
