"""Physically-motivated RAW sensor simulator (IMX135-like defaults).

Clean sRGB images are run *backwards* through a camera model so every ISP
stage can be scored against exact ground truth:

  sRGB -> linear sRGB -> camera RGB (inverse CCM) -> x illuminant
       -> lens shading (vignetting + colour shading) -> Bayer GRBG sampling
       -> Poisson shot noise + Gaussian read noise (electrons) -> analog gain
       -> + black level -> 10-bit quantisation/clipping -> defective pixels
       -> uint16 Plain16

These are SYNTHETIC frames. Parameters are plausible for a 1.12 um BSI
sensor, not calibrated measurements of a real IMX135.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from camera_isp.io import metadata_reader as mr
from camera_isp.io.raw_reader import RawSpec, write_plain16
from camera_isp.isp.rgb_stages import srgb_eotf, srgb_oetf
from camera_isp.raw.bayer import cfa_index_map, mosaic

# camera RGB = CAM_FROM_SRGB @ linear sRGB  (rows sum to 1: white stays white)
CAM_FROM_SRGB = np.array([[0.74, 0.22, 0.04],
                          [0.12, 0.78, 0.10],
                          [0.04, 0.30, 0.66]], np.float64)
CCM_TRUE = np.linalg.inv(CAM_FROM_SRGB)  # what a calibrated .ccm would hold


@dataclass
class SensorModel:
    spec: RawSpec = field(default_factory=RawSpec)
    full_well_e: float = 4500.0       # electrons at base gain mapped to white
    read_noise_e: float = 2.5         # pre-gain read noise (e-)
    adc_noise_dn: float = 0.6         # post-gain read noise (DN)
    vignette_k: tuple = (0.30, 0.18)  # radial falloff r^2, r^4 coefficients (G)
    color_shading: tuple = (1.08, 1.0, 0.90)  # R/G/B falloff multipliers
    defect_density: float = 2e-4      # fraction of defective pixels

    def shading_map(self, h: int, w: int) -> np.ndarray:
        """(H, W, 3) multiplicative attenuation, 1.0 at the optical centre."""
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)
        r2 = ((x - (w - 1) / 2) ** 2 + (y - (h - 1) / 2) ** 2) / (((w - 1) / 2) ** 2 + ((h - 1) / 2) ** 2)
        a, b = self.vignette_k
        out = np.empty((h, w, 3), np.float32)
        for c, s in enumerate(self.color_shading):
            out[..., c] = 1.0 / (1.0 + s * a * r2 + s * b * r2 * r2)
        return out


def prepare_scene(img_u8: np.ndarray, width: int, height: int) -> np.ndarray:
    """Centre-crop to the sensor aspect ratio and resize to sensor resolution."""
    h, w = img_u8.shape[:2]
    target = width / height
    if w / h > target:
        nw = int(round(h * target)); x0 = (w - nw) // 2
        img_u8 = img_u8[:, x0:x0 + nw]
    else:
        nh = int(round(w / target)); y0 = (h - nh) // 2
        img_u8 = img_u8[y0:y0 + nh]
    interp = cv2.INTER_LANCZOS4 if img_u8.shape[1] < width else cv2.INTER_AREA
    return cv2.resize(img_u8, (width, height), interpolation=interp)


def simulate_raw(srgb: np.ndarray, illuminant, model: SensorModel, analog_gain: float = 1.0,
                 rng: np.random.Generator | None = None, defects: bool = True,
                 shading: bool = True):
    """srgb float in [0,1], (H, W, 3). Returns (raw uint16, truth dict)."""
    rng = rng or np.random.default_rng(0)
    spec = model.spec
    h, w = srgb.shape[:2]
    lin = srgb_eotf(srgb).astype(np.float64)
    cam = lin @ CAM_FROM_SRGB.T
    cam = cam * np.asarray(illuminant, np.float64)[None, None, :]
    if shading:
        cam = cam * model.shading_map(h, w)
    cfa = mosaic(np.clip(cam, 0, None).astype(np.float32), spec.bayer_pattern)

    # photo-electrons collected at this exposure (higher gain = fewer photons)
    fw = model.full_well_e / analog_gain
    electrons = rng.poisson(np.clip(cfa, 0, None) * fw).astype(np.float32)
    electrons += rng.normal(0, model.read_noise_e, cfa.shape).astype(np.float32)
    span = spec.white_level - spec.black_level
    dn = electrons / fw * span + rng.normal(0, model.adc_noise_dn, cfa.shape) + spec.black_level
    dn = np.clip(np.round(dn), 0, (1 << spec.bit_depth) - 1)

    defect_mask = np.zeros(cfa.shape, bool)
    if defects and model.defect_density > 0:
        n = int(model.defect_density * cfa.size)
        idx = rng.choice(cfa.size, n, replace=False)
        kind = rng.integers(0, 3, n)  # 0 hot, 1 dead, 2 stuck
        flat = dn.reshape(-1)
        flat[idx[kind == 0]] = spec.white_level
        flat[idx[kind == 1]] = spec.black_level
        flat[idx[kind == 2]] = rng.integers(int(spec.black_level), int(spec.white_level), (kind == 2).sum())
        defect_mask.reshape(-1)[idx] = True

    truth = {"srgb": srgb.astype(np.float32), "defects": defect_mask,
             "illuminant": np.asarray(illuminant, np.float64) / illuminant[1]}
    return dn.astype(np.uint16), truth


def write_frame(out_dir: Path, name: str, raw: np.ndarray, truth: dict, meta: dict,
                ccm: np.ndarray = CCM_TRUE) -> Path:
    d = Path(out_dir) / name
    d.mkdir(parents=True, exist_ok=True)
    write_plain16(d / f"{name}.plain16", raw)
    mr.write_meta(d / f"{name}.meta", meta)
    mr.write_white_point(d / f"{name}.wp", truth["illuminant"])
    mr.write_ccm(d / f"{name}.ccm", ccm)
    cv2.imwrite(str(d / f"{name}.jpg"), cv2.cvtColor((truth["srgb"] * 255).astype(np.uint8), cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 92])
    np.savez_compressed(d / f"{name}.truth.npz", defects=np.packbits(truth["defects"]),
                        shape=np.array(truth["defects"].shape))
    return d


# 24-patch ColorChecker, sRGB D65 8-bit (BabelColor averages, rounded)
COLORCHECKER_SRGB = np.array([
    [115, 82, 68], [194, 150, 130], [98, 122, 157], [87, 108, 67], [133, 128, 177], [103, 189, 170],
    [214, 126, 44], [80, 91, 166], [193, 90, 99], [94, 60, 108], [157, 188, 64], [224, 163, 46],
    [56, 61, 150], [70, 148, 73], [175, 54, 60], [231, 199, 31], [187, 86, 149], [8, 133, 161],
    [243, 243, 242], [200, 200, 200], [160, 160, 160], [122, 122, 121], [85, 85, 85], [52, 52, 52],
], np.uint8)


def colorchecker_image(width: int, height: int, border: int = 40) -> tuple[np.ndarray, list]:
    """Render a 6x4 chart; returns (uint8 image, list of patch rectangles)."""
    img = np.full((height, width, 3), 30, np.uint8)
    pw = (width - 7 * border) // 6
    ph = (height - 5 * border) // 4
    rects = []
    for i, col in enumerate(COLORCHECKER_SRGB):
        r, c = divmod(i, 6)
        x0 = border + c * (pw + border); y0 = border + r * (ph + border)
        img[y0:y0 + ph, x0:x0 + pw] = col
        rects.append((y0, y0 + ph, x0, x0 + pw))
    return img, rects
