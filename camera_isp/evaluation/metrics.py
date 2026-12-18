"""Image-quality metrics used across experiments."""
from __future__ import annotations

import numpy as np
from skimage.color import deltaE_ciede2000, rgb2lab
from skimage.metrics import structural_similarity


def _crop(x, b):
    return x[b:-b, b:-b] if b else x


def psnr(a: np.ndarray, b: np.ndarray, border: int = 8, data_range: float = 1.0) -> float:
    a, b = _crop(np.clip(a, 0, data_range), border), _crop(np.clip(b, 0, data_range), border)
    mse = float(np.mean((a.astype(np.float64) - b) ** 2))
    return float("inf") if mse == 0 else 10 * np.log10(data_range ** 2 / mse)


def ssim(a: np.ndarray, b: np.ndarray, border: int = 8) -> float:
    a, b = _crop(np.clip(a, 0, 1), border), _crop(np.clip(b, 0, 1), border)
    return float(structural_similarity(a, b, channel_axis=-1, data_range=1.0))


def delta_e2000(a_srgb: np.ndarray, b_srgb: np.ndarray) -> np.ndarray:
    """Per-pixel CIEDE2000 between two display-referred sRGB images."""
    return deltaE_ciede2000(rgb2lab(np.clip(a_srgb, 0, 1)), rgb2lab(np.clip(b_srgb, 0, 1)))


def noise_sigma_flat(img: np.ndarray, ref: np.ndarray) -> float:
    """Std-dev of the residual – a noise-variance style measure (lower is better)."""
    return float(np.std(img.astype(np.float64) - ref))


def detection_scores(pred: np.ndarray, truth: np.ndarray) -> dict:
    tp = int((pred & truth).sum()); fp = int((pred & ~truth).sum()); fn = int((~pred & truth).sum())
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1)}
