"""RGB-domain ISP stages: white balance, colour correction, tone/gamma,
colour space conversion, denoising, sharpening.

Domain conventions
------------------
* "linear camera RGB": after demosaic, float32, 1.0 = sensor white
* "linear sRGB":       after CCM
* "display RGB":       after tone mapping + sRGB OETF, float32 in [0, 1]
"""
from __future__ import annotations

import cv2
import numpy as np

# --------------------------------------------------------------------------
# 5.6 White balance – illuminant estimation (returns camera-RGB white, G=1)
# --------------------------------------------------------------------------

def _valid(img, lo=0.01, hi=0.95):
    m = (img.max(-1) < hi) & (img.min(-1) > lo)
    return img[m] if m.sum() > 100 else img.reshape(-1, 3)


def wb_gray_world(img: np.ndarray) -> np.ndarray:
    e = _valid(img).mean(0)
    return e / e[1]


def wb_white_patch(img: np.ndarray, percentile: float = 99.0) -> np.ndarray:
    v = _valid(img)
    e = np.percentile(v, percentile, axis=0)
    return e / e[1]


def wb_shades_of_gray(img: np.ndarray, p: float = 6.0) -> np.ndarray:
    v = _valid(img).astype(np.float64)
    e = np.power(np.mean(np.power(v, p), 0), 1 / p)
    return e / e[1]


def wb_gray_edge(img: np.ndarray, sigma: float = 1.0, p: float = 6.0) -> np.ndarray:
    """First-order Gray-Edge (van de Weijer et al. 2007)."""
    sat = img.max(-1) >= 0.95
    sat = cv2.dilate(sat.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    e = []
    for c in range(3):
        ch = cv2.GaussianBlur(img[..., c], (0, 0), sigma)
        gx = cv2.Sobel(ch, cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(ch, cv2.CV_32F, 0, 1)
        mag = np.sqrt(gx ** 2 + gy ** 2)[~sat].astype(np.float64)
        e.append(np.power(np.mean(mag ** p), 1 / p))
    e = np.asarray(e)
    return e / e[1]


WB_METHODS = {
    "gray_world": wb_gray_world,
    "white_patch": wb_white_patch,
    "shades_of_gray": wb_shades_of_gray,
    "gray_edge": wb_gray_edge,
}


def apply_white_balance(img: np.ndarray, illuminant: np.ndarray) -> np.ndarray:
    gains = 1.0 / np.asarray(illuminant, np.float32)
    gains = gains / gains[1]
    return img * gains[None, None, :]


def angular_error_deg(est: np.ndarray, gt: np.ndarray) -> float:
    a, b = np.asarray(est, float), np.asarray(gt, float)
    cos = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


# --------------------------------------------------------------------------
# 5.7 Colour correction
# --------------------------------------------------------------------------

def apply_ccm(img: np.ndarray, ccm: np.ndarray) -> np.ndarray:
    h, w, _ = img.shape
    return (img.reshape(-1, 3) @ np.asarray(ccm, np.float32).T).reshape(h, w, 3)


def fit_ccm(src: np.ndarray, dst: np.ndarray, white_preserving: bool = True) -> np.ndarray:
    """Least-squares 3x3 CCM from colour-chart patches (N,3)->(N,3).

    With ``white_preserving`` each row is constrained to sum to 1 so neutral
    colours stay neutral after white balance.
    """
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    if not white_preserving:
        M, *_ = np.linalg.lstsq(src, dst, rcond=None)
        return M.T
    # substitute m_i2 = 1 - m_i0 - m_i1
    A = np.stack([src[:, 0] - src[:, 2], src[:, 1] - src[:, 2]], 1)
    M = np.zeros((3, 3))
    for i in range(3):
        coef, *_ = np.linalg.lstsq(A, dst[:, i] - src[:, 2], rcond=None)
        M[i] = [coef[0], coef[1], 1 - coef.sum()]
    return M


# --------------------------------------------------------------------------
# 5.9 Gamma and tone mapping
# --------------------------------------------------------------------------

def srgb_oetf(lin: np.ndarray) -> np.ndarray:
    lin = np.clip(lin, 0, 1)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(lin, 1 / 2.4) - 0.055).astype(np.float32)


def srgb_eotf(v: np.ndarray) -> np.ndarray:
    v = np.clip(v, 0, 1)
    return np.where(v <= 0.04045, v / 12.92, np.power((v + 0.055) / 1.055, 2.4)).astype(np.float32)


def gamma_power(lin: np.ndarray, gamma: float = 2.2) -> np.ndarray:
    return np.power(np.clip(lin, 0, 1), 1 / gamma).astype(np.float32)


def luminance(lin: np.ndarray) -> np.ndarray:
    return lin @ np.array([0.2126, 0.7152, 0.0722], np.float32)


def tone_map_reinhard(lin: np.ndarray, key: float = 0.18, white: float | None = None) -> np.ndarray:
    """Global Reinhard (2002) operator applied to luminance, chroma ratios kept."""
    L = luminance(lin)
    Lavg = np.exp(np.mean(np.log(L + 1e-4)))
    Ls = key / Lavg * L
    Lw = white if white is not None else max(float(Ls.max()), 1e-3)
    Ld = Ls * (1 + Ls / Lw ** 2) / (1 + Ls)
    ratio = Ld / np.maximum(L, 1e-6)
    return np.clip(lin * ratio[..., None], 0, 1).astype(np.float32)


def tone_map_filmic(lin: np.ndarray, exposure: float = 1.0) -> np.ndarray:
    """Hable/Uncharted-2 filmic curve, normalised so linear white W=11.2 maps to 1."""
    def f(x):
        A, B, C, D, E, F = 0.15, 0.50, 0.10, 0.20, 0.02, 0.30
        return ((x * (A * x + C * B) + D * E) / (x * (A * x + B) + D * F)) - E / F
    return np.clip(f(lin * exposure * 2.0) / f(11.2), 0, 1).astype(np.float32)


# --------------------------------------------------------------------------
# 5.10 Colour space processing (BT.601 full-range YCbCr)
# --------------------------------------------------------------------------
_RGB2YCC = np.array([[0.299, 0.587, 0.114],
                     [-0.168736, -0.331264, 0.5],
                     [0.5, -0.418688, -0.081312]], np.float32)
_YCC2RGB = np.linalg.inv(_RGB2YCC).astype(np.float32)


def rgb_to_ycbcr(rgb: np.ndarray) -> np.ndarray:
    ycc = rgb @ _RGB2YCC.T
    ycc[..., 1:] += 0.5
    return ycc


def ycbcr_to_rgb(ycc: np.ndarray) -> np.ndarray:
    y = ycc.copy()
    y[..., 1:] -= 0.5
    return y @ _YCC2RGB.T


def rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(np.clip(rgb, 0, 1).astype(np.float32), cv2.COLOR_RGB2HSV)


# --------------------------------------------------------------------------
# 5.8 Noise reduction (display-referred, luma/chroma separated)
# --------------------------------------------------------------------------

def _u8(x):
    return np.clip(x * 255 + 0.5, 0, 255).astype(np.uint8)


def denoise_gaussian(img: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    return cv2.GaussianBlur(img, (0, 0), sigma)


def denoise_bilateral(img: np.ndarray, d: int = 7, sigma_color: float = 0.08, sigma_space: float = 3) -> np.ndarray:
    return cv2.bilateralFilter(img.astype(np.float32), d, sigma_color, sigma_space)


def denoise_nlm_ycc(img: np.ndarray, h_luma: float = 6.0, h_chroma: float = 10.0,
                    template: int = 7, search: int = 21) -> np.ndarray:
    """Non-local means with separate luma and (stronger) chroma strength."""
    ycc = rgb_to_ycbcr(np.clip(img, 0, 1))
    y = cv2.fastNlMeansDenoising(_u8(ycc[..., 0]), None, h_luma, template, search)
    cb = cv2.fastNlMeansDenoising(_u8(ycc[..., 1]), None, h_chroma, template, search)
    cr = cv2.fastNlMeansDenoising(_u8(ycc[..., 2]), None, h_chroma, template, search)
    out = np.dstack([y, cb, cr]).astype(np.float32) / 255
    return np.clip(ycbcr_to_rgb(out), 0, 1)


def denoise_chroma_only(img: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    ycc = rgb_to_ycbcr(img)
    for c in (1, 2):
        ycc[..., c] = cv2.GaussianBlur(ycc[..., c], (0, 0), sigma)
    return np.clip(ycbcr_to_rgb(ycc), 0, 1)


# --------------------------------------------------------------------------
# 5.11 Sharpening / anti-aliasing
# --------------------------------------------------------------------------

def sharpen_unsharp_luma(img: np.ndarray, amount: float = 0.6, sigma: float = 1.0,
                         threshold: float = 0.01) -> np.ndarray:
    """Unsharp mask on luma only (avoids colour fringes), with a noise threshold."""
    ycc = rgb_to_ycbcr(img)
    y = ycc[..., 0]
    detail = y - cv2.GaussianBlur(y, (0, 0), sigma)
    detail = np.where(np.abs(detail) > threshold, detail, 0)
    ycc[..., 0] = y + amount * detail
    return np.clip(ycbcr_to_rgb(ycc), 0, 1)


def anti_alias(img: np.ndarray, sigma: float = 0.5) -> np.ndarray:
    return cv2.GaussianBlur(img, (0, 0), sigma)
