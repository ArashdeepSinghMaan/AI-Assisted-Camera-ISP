"""RAW-domain ISP stages: black level, defective pixels, lens shading."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from camera_isp.raw.bayer import merge_planes, split_planes

# --------------------------------------------------------------------------
# 5.2 Black-level correction
# --------------------------------------------------------------------------

def black_level_correct(raw: np.ndarray, black_level, white_level: float) -> np.ndarray:
    """Subtract black level and normalise to [0, 1] float32.

    ``black_level`` may be a scalar, a 4-tuple per CFA tile site, or a full
    (H, W) map B(x, y). Negative results (read noise below the pedestal) are
    clipped to zero, as the README requires.
    """
    x = raw.astype(np.float32)
    bl = np.asarray(black_level, dtype=np.float32)
    if bl.ndim == 1 and bl.size == 4:
        bl = merge_planes(np.broadcast_to(bl[:, None, None], (4, *[s // 2 for s in raw.shape])).copy())
    out = (x - bl) / (float(white_level) - bl)
    return np.clip(out, 0.0, 1.0)


def estimate_black_level(dark_frame: np.ndarray) -> np.ndarray:
    """Per-CFA-site black level from a dark (capped-lens) frame: robust median."""
    return np.array([np.median(p) for p in split_planes(dark_frame)], dtype=np.float32)


# --------------------------------------------------------------------------
# 5.3 Dead / stuck / hot pixel correction
# --------------------------------------------------------------------------
import cv2  # noqa: E402

_RING_K = np.ones((3, 3), np.uint8)
_RING_K[1, 1] = 0  # 8 same-colour neighbours (distance 2 on the mosaic)


def _ring_values(p: np.ndarray, ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
    """(n, 8) neighbour values of selected sites in a CFA plane (reflect border)."""
    q = np.pad(p, 1, mode="reflect")
    offs = [(dy, dx) for dy in range(3) for dx in range(3) if not (dy == 1 and dx == 1)]
    return np.stack([q[ys + dy, xs + dx] for dy, dx in offs], 1)


def _median8(v: np.ndarray) -> np.ndarray:
    part = np.partition(v, (3, 4), axis=1)
    return 0.5 * (part[:, 3] + part[:, 4])


def detect_defects(x: np.ndarray, rel_thresh: float = 0.35, abs_thresh: float = 0.06,
                   mad_k: float = 6.0, noise_ab: tuple[float, float] | None = None,
                   noise_k: float = 6.0) -> np.ndarray:
    """Flag pixels that deviate strongly from their same-colour neighbourhood.

    Two-stage detector on normalised RAW:
      1. fast screen: pixel lies outside [min, max] of its 8 same-colour
         neighbours by more than ``abs_thresh`` (grey morphology, OpenCV);
      2. confirm: |x - med| > max(abs_thresh, rel_thresh*med, mad_k*MAD) with
         med/MAD over the same 8 neighbours.
    If ``noise_ab=(a, b)`` from a calibrated noise profile is given, both
    thresholds are raised to ``noise_k * sqrt(a*x + b)`` so that high-ISO shot
    noise is not mistaken for defects.
    Catches hot, dead and stuck pixels; the median tolerates up to 3
    defective neighbours, so small clusters are also handled.
    """
    planes = split_planes(x)
    out = np.zeros(planes.shape, dtype=bool)
    for i, p in enumerate(planes):
        p32 = np.ascontiguousarray(p, dtype=np.float32)
        mx = cv2.dilate(p32, _RING_K, borderType=cv2.BORDER_REFLECT)
        mn = cv2.erode(p32, _RING_K, borderType=cv2.BORDER_REFLECT)
        if noise_ab is not None:
            a, b = noise_ab
            nthr = noise_k * np.sqrt(np.clip(a * 0.5 * (mx + mn) + b, 0, None))
            t1 = np.maximum(abs_thresh, nthr)
        else:
            t1 = abs_thresh
        ys, xs = np.nonzero((p32 > mx + t1) | (p32 < mn - t1))
        if ys.size == 0:
            continue
        ring = _ring_values(p32, ys, xs)
        med = _median8(ring)
        mad = _median8(np.abs(ring - med[:, None]))
        dev = np.abs(p32[ys, xs] - med)
        thr = np.maximum(np.maximum(abs_thresh, rel_thresh * med), mad_k * mad)
        if noise_ab is not None:
            thr = np.maximum(thr, noise_k * np.sqrt(np.clip(noise_ab[0] * med + noise_ab[1], 0, None)))
        keep = dev > thr
        out[i, ys[keep], xs[keep]] = True
    return merge_planes(out)


def correct_defects(x: np.ndarray, mask: np.ndarray | None = None, **kw) -> tuple[np.ndarray, np.ndarray]:
    """Replace defective pixels with the median of same-colour neighbours."""
    if mask is None:
        mask = detect_defects(x, **kw)
    planes = split_planes(x).astype(np.float32, copy=True)
    mplanes = split_planes(mask)
    for i in range(4):
        ys, xs = np.nonzero(mplanes[i])
        if ys.size:
            planes[i][ys, xs] = _median8(_ring_values(planes[i], ys, xs))
    return merge_planes(planes), mask


# --------------------------------------------------------------------------
# 5.4 Lens shading correction
# --------------------------------------------------------------------------

def calibrate_lens_shading(flat_field: np.ndarray, grid: tuple[int, int] = (17, 13),
                           smooth_sigma: float = 1.0) -> np.ndarray:
    """Build a per-CFA-site gain table G from a normalised flat-field frame.

    The flat field is averaged on a coarse grid per tile site (robust to noise),
    smoothed, and inverted relative to its maximum. Returns (4, gh, gw) gains.
    """
    planes = split_planes(flat_field)
    gw, gh = grid
    tables = []
    for p in planes:
        h, w = p.shape
        ys = np.linspace(0, h, gh + 1).astype(int)
        xs = np.linspace(0, w, gw + 1).astype(int)
        t = np.array([[p[ys[j]:ys[j + 1], xs[i]:xs[i + 1]].mean() for i in range(gw)]
                      for j in range(gh)], dtype=np.float32)
        t = ndimage.gaussian_filter(t, smooth_sigma, mode="nearest")
        tables.append(t.max() / np.maximum(t, 1e-6))
    # normalise so the G sites' max gain region (centre) is ~1 and colour ratios
    # between channels are kept (colour shading is corrected too)
    return np.stack(tables)


def calibrate_lens_shading_radial(flat_field: np.ndarray, order: int = 3,
                                  grid: tuple[int, int] = (33, 25)) -> np.ndarray:
    """Fit 1/G(r) = 1 + a1 r^2 + a2 r^4 + a3 r^6 per CFA site, return a dense grid table.

    Radial models extrapolate cleanly into the corners where block-averaged
    grids under-estimate the fall-off.
    """
    planes = split_planes(flat_field).astype(np.float64)
    gw, gh = grid
    tables = []
    for p in planes:
        h, w = p.shape
        small = ndimage.zoom(ndimage.uniform_filter(p, 9), (48 / h, 64 / w), order=1)
        sh, sw = small.shape
        yy, xx = np.mgrid[0:sh, 0:sw]
        cy, cx = (sh - 1) / 2, (sw - 1) / 2
        r2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / (cx ** 2 + cy ** 2)
        A = np.stack([r2.ravel() ** (k + 1) for k in range(order)], 1)
        # model: p = c / (1 + sum a_k r^2k)  ->  c/p - 1 = sum a_k r^2k ; c ~ centre value
        c = small[int(cy) - 2:int(cy) + 3, int(cx) - 2:int(cx) + 3].mean()
        a, *_ = np.linalg.lstsq(A, (c / np.maximum(small, 1e-6) - 1).ravel(), rcond=None)
        # evaluate at grid-cell centres (same convention as cv2.resize in apply)
        gy, gx = np.mgrid[0:gh, 0:gw].astype(np.float64)
        px = (gx + 0.5) / gw * w - 0.5
        py = (gy + 0.5) / gh * h - 0.5
        gr2 = ((px - (w - 1) / 2) ** 2 + (py - (h - 1) / 2) ** 2) / (((w - 1) / 2) ** 2 + ((h - 1) / 2) ** 2)
        tables.append(1 + sum(a[k] * gr2 ** (k + 1) for k in range(order)))
    t = np.stack(tables).astype(np.float32)
    return t


def apply_lens_shading(x: np.ndarray, gain_table: np.ndarray) -> np.ndarray:
    """I_corr(x, y, c) = I_in(x, y, c) * G(x, y, c), G bilinearly upsampled per site."""
    import cv2

    planes = split_planes(x)
    h, w = planes.shape[1:]
    out = np.empty_like(planes)
    for i in range(4):
        g = cv2.resize(gain_table[i], (w, h), interpolation=cv2.INTER_LINEAR)
        out[i] = planes[i] * g
    return merge_planes(out)
