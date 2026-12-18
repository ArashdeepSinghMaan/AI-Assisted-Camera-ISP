"""Generate the synthetic IMX135-style dataset (INTEL-TAU file layout).

Outputs (default: datasets/synthetic_imx135/):
  frame_XXX/{.plain16,.meta,.wp,.ccm,.jpg,.truth.npz}   full-res scene frames
  calib/flat_XX/... and calib/dark/...                   calibration captures
  calib/chart/...                                        ColorChecker capture

Evaluation scenes (astronaut, chelsea, coffee) are disjoint from the scenes
used to train the neural denoiser (see camera_isp/ai/data.py).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import skimage.data as skd

from camera_isp.synthetic.sensor_sim import (SensorModel, colorchecker_image, prepare_scene,
                                             simulate_raw, write_frame)

EVAL_SCENES = {"astronaut": skd.astronaut, "chelsea": skd.chelsea, "coffee": skd.coffee}
ISO_GAINS = {100: 1.0, 400: 4.0, 1600: 16.0, 6400: 64.0}
ILLUMINANTS = {  # camera-RGB white points (R/G, 1, B/G)
    "daylight": (0.55, 1.0, 0.62), "cloudy": (0.50, 1.0, 0.72), "tungsten": (0.82, 1.0, 0.36),
    "fluorescent": (0.66, 1.0, 0.50), "shade": (0.45, 1.0, 0.85), "sunset": (0.74, 1.0, 0.42),
}


def main(out: Path, seed: int = 0):
    rng = np.random.default_rng(seed)
    model = SensorModel()
    W, H = model.spec.width, model.spec.height
    index = []
    illum_names = list(ILLUMINANTS)
    k = 0
    for s_i, (scene, loader) in enumerate(EVAL_SCENES.items()):
        srgb = prepare_scene(loader(), W, H).astype(np.float32) / 255
        for iso, gain in ISO_GAINS.items():
            k += 1
            ill_name = illum_names[(s_i * 4 + k) % len(illum_names)]
            raw, truth = simulate_raw(srgb, ILLUMINANTS[ill_name], model, gain, rng)
            name = f"frame_{k:03d}"
            meta = {"scene": scene, "iso": iso, "analog_gain": gain, "exposure_ms": 33.0 / gain * 4,
                    "illuminant": ill_name, "sensor": "IMX135 (synthetic)", "bayer": "GRBG",
                    "black_level": 64, "white_level": 1023}
            write_frame(out, name, raw, truth, meta)
            index.append({"name": name, **meta})
            print(name, scene, iso, ill_name, flush=True)

    calib = out / "calib"
    # flat-field captures for lens-shading calibration (uniform grey, daylight)
    flat = np.full((H, W, 3), 0.75, np.float32)
    for i in range(4):
        raw, truth = simulate_raw(flat, ILLUMINANTS["daylight"], model, 1.0, rng)
        write_frame(calib, f"flat_{i:02d}", raw, truth, {"type": "flat_field", "analog_gain": 1.0})
    # dark frame (lens capped)
    raw, truth = simulate_raw(np.zeros((H, W, 3), np.float32), ILLUMINANTS["daylight"], model, 1.0, rng)
    write_frame(calib, "dark", raw, truth, {"type": "dark", "analog_gain": 1.0})
    # ColorChecker under tungsten
    chart, rects = colorchecker_image(W, H)
    raw, truth = simulate_raw(chart.astype(np.float32) / 255, ILLUMINANTS["tungsten"], model, 1.0, rng)
    write_frame(calib, "chart", raw, truth, {"type": "colorchecker", "analog_gain": 1.0})
    (calib / "chart" / "patches.json").write_text(json.dumps(rects))
    # photon-transfer captures: flat field at several gains and levels
    for gain in (1.0, 4.0, 16.0):
        for lvl in (0.05, 0.15, 0.35, 0.6, 0.85):
            raw, truth = simulate_raw(np.full((256, 256, 3), lvl, np.float32), (1, 1, 1), model, gain, rng,
                                      defects=False, shading=False)
            write_frame(calib / "ptc", f"g{gain:g}_l{lvl:g}", raw, truth,
                        {"type": "ptc", "analog_gain": gain, "level": lvl})
    (out / "index.json").write_text(json.dumps(index, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="datasets/synthetic_imx135")
    main(Path(ap.parse_args().out))
