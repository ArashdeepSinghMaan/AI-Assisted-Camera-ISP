"""End-to-end classical ISP pipeline with per-stage timing.

RAW (uint16) -> BLC -> DPC -> LSC -> demosaic -> WB -> CCM -> tone map
             -> sRGB OETF -> denoise (YCbCr) -> sharpen -> display RGB
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from camera_isp.io.raw_reader import RawSpec
from camera_isp.isp import rgb_stages as rgb
from camera_isp.isp.demosaicing import demosaic
from camera_isp.isp.raw_stages import apply_lens_shading, black_level_correct, correct_defects


@dataclass
class ISPConfig:
    spec: RawSpec = field(default_factory=RawSpec)
    dpc: bool = True
    noise_profile: object | None = None  # calibration.noise_profile.NoiseProfile
    lsc_table: np.ndarray | None = None
    demosaic: str = "malvar"
    wb: str = "metadata"                 # 'metadata' | estimator name | 'none'
    ccm: np.ndarray | None = None
    tone_map: str = "none"               # 'none' | 'reinhard' | 'filmic'
    denoise: str = "nlm"                 # 'none' | 'nlm' | 'bilateral' | 'chroma' | 'neural' | 'adaptive'
    denoise_strength: float = 6.0        # NLM luma h (chroma uses 1.6x)
    neural_denoiser: Callable[[np.ndarray], np.ndarray] | None = None
    sharpen: float = 0.0                 # unsharp amount on luma


def adaptive_denoise_strength(analog_gain: float) -> float:
    """Rule-based scene-adaptive parameter (README section 7).

    Shot-noise std in the display domain grows ~sqrt(gain); NLM 'h' is set
    proportional to it. Constants were fitted on the training scenes (see
    experiments/adaptive_isp.py), never on the evaluation scenes.
    """
    return float(np.clip(2.2 * np.sqrt(analog_gain) + 0.5, 0.0, 30.0))


def run_isp(raw: np.ndarray, cfg: ISPConfig, white_point: np.ndarray | None = None,
            meta: dict | None = None) -> tuple[np.ndarray, dict]:
    t: dict[str, float] = {}
    s = cfg.spec

    def tick(name, t0):
        t[name] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter(); x = black_level_correct(raw, s.black_level, s.white_level); tick("black_level", t0)
    gain = float((meta or {}).get("analog_gain", 1.0))
    if cfg.dpc:
        ab = cfg.noise_profile.ab(gain) if cfg.noise_profile is not None else None
        t0 = time.perf_counter(); x, _ = correct_defects(x, noise_ab=ab); tick("dead_pixel", t0)
    if cfg.lsc_table is not None:
        t0 = time.perf_counter(); x = apply_lens_shading(x, cfg.lsc_table); tick("lens_shading", t0)
    t0 = time.perf_counter(); img = demosaic(x, s.bayer_pattern, cfg.demosaic); tick("demosaic", t0)

    t0 = time.perf_counter()
    if cfg.wb == "metadata" and white_point is not None:
        illum = white_point
    elif cfg.wb in rgb.WB_METHODS:
        illum = rgb.WB_METHODS[cfg.wb](img)
    else:
        illum = np.ones(3)
    img = rgb.apply_white_balance(img, illum); tick("white_balance", t0)

    if cfg.ccm is not None:
        t0 = time.perf_counter(); img = rgb.apply_ccm(img, cfg.ccm); tick("color_correction", t0)

    t0 = time.perf_counter()
    if cfg.tone_map == "reinhard":
        img = rgb.tone_map_reinhard(img)
    elif cfg.tone_map == "filmic":
        img = rgb.tone_map_filmic(img)
    img = rgb.srgb_oetf(img); tick("tone_gamma", t0)

    t0 = time.perf_counter()
    mode = cfg.denoise
    h = cfg.denoise_strength
    if mode == "adaptive":
        h, mode = adaptive_denoise_strength(gain), "nlm"
    if mode == "nlm" and h > 0:
        img = rgb.denoise_nlm_ycc(img, h_luma=h, h_chroma=1.6 * h)
    elif mode == "bilateral":
        img = rgb.denoise_bilateral(img)
    elif mode == "chroma":
        img = rgb.denoise_chroma_only(img)
    elif mode == "neural" and cfg.neural_denoiser is not None:
        img = cfg.neural_denoiser(img)
    tick("denoise", t0)

    if cfg.sharpen > 0:
        t0 = time.perf_counter(); img = rgb.sharpen_unsharp_luma(img, cfg.sharpen); tick("sharpen", t0)
    return np.clip(img, 0, 1).astype(np.float32), t
