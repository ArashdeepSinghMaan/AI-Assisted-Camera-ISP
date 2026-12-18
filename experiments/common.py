"""Shared loaders, calibration and scene sets for the experiments."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import skimage.data as skd

from camera_isp.calibration.noise_profile import fit_noise_profile, ptc_points, NoiseProfile
from camera_isp.io import metadata_reader as mr
from camera_isp.io.raw_reader import RawSpec, read_plain16
from camera_isp.isp.raw_stages import (black_level_correct, calibrate_lens_shading,
                                       calibrate_lens_shading_radial, correct_defects)
from camera_isp.synthetic.sensor_sim import prepare_scene

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets" / "synthetic_imx135"
RESULTS = ROOT / "results"
SPEC = RawSpec()

# Native-resolution "detail set". Evaluation scenes never enter training.
EVAL_SCENES = {"astronaut": skd.astronaut, "chelsea": skd.chelsea, "coffee": skd.coffee}


def _gray_to_rgb(img, tint):
    g = img.astype(np.float32) / 255
    return (np.clip(g[..., None] * np.asarray(tint, np.float32), 0, 1) * 255).astype(np.uint8)


TRAIN_SCENES = {
    "rocket": skd.rocket,
    "hubble": skd.hubble_deep_field,
    "ihc": skd.immunohistochemistry,
    "brick": lambda: _gray_to_rgb(skd.brick(), (1.0, 0.8, 0.65)),
    "grass": lambda: _gray_to_rgb(skd.grass(), (0.6, 0.9, 0.5)),
    "gravel": lambda: _gray_to_rgb(skd.gravel(), (0.9, 0.85, 0.8)),
    "camera": lambda: _gray_to_rgb(skd.camera(), (0.95, 0.95, 1.0)),
}

ISO_GAINS = {100: 1.0, 400: 4.0, 1600: 16.0, 6400: 64.0}


def even_crop(img):
    h, w = img.shape[:2]
    return img[: h - h % 4, : w - w % 4]


def load_scene(loader) -> np.ndarray:
    return even_crop(loader()[..., :3]).astype(np.float32) / 255


def load_frame(name: str):
    d = DATA / name
    raw = read_plain16(d / f"{name}.plain16", SPEC)
    meta = mr.read_meta(d / f"{name}.meta")
    wp = mr.read_white_point(d / f"{name}.wp")
    ccm = mr.read_ccm(d / f"{name}.ccm")
    t = np.load(d / f"{name}.truth.npz")
    defects = np.unpackbits(t["defects"])[: raw.size].reshape(raw.shape).astype(bool)
    return raw, meta, wp, ccm, defects


@lru_cache(None)
def frame_ground_truth(scene: str) -> np.ndarray:
    return prepare_scene(EVAL_SCENES[scene](), SPEC.width, SPEC.height).astype(np.float32) / 255


def frame_index() -> list[dict]:
    return json.loads((DATA / "index.json").read_text())


@lru_cache(None)
def noise_profile() -> NoiseProfile:
    groups: dict[float, list] = {}
    for d in sorted((DATA / "calib" / "ptc").iterdir()):
        meta = mr.read_meta(d / f"{d.name}.meta")
        raw = np.fromfile(d / f"{d.name}.plain16", "<u2").reshape(256, 256)
        groups.setdefault(meta["analog_gain"], []).append((raw.astype(np.float32) - SPEC.black_level)
                                                          / (SPEC.white_level - SPEC.black_level))
    return fit_noise_profile({g: ptc_points(v) for g, v in groups.items()})


@lru_cache(None)
def flat_field_mean() -> np.ndarray:
    flats = []
    for i in range(4):
        n = f"flat_{i:02d}"
        x = black_level_correct(read_plain16(DATA / "calib" / n / f"{n}.plain16"), SPEC.black_level, SPEC.white_level)
        flats.append(correct_defects(x)[0])
    return np.mean(flats, 0)


@lru_cache(None)
def lsc_table(method: str = "radial") -> np.ndarray:
    F = flat_field_mean()
    if method == "radial":
        return calibrate_lens_shading_radial(F)
    if method == "grid17":
        return calibrate_lens_shading(F, (17, 13))
    if method == "grid33":
        return calibrate_lens_shading(F, (33, 25))
    raise KeyError(method)


def save_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)

    def conv(o):
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    path.write_text(json.dumps(obj, indent=1, default=conv))
