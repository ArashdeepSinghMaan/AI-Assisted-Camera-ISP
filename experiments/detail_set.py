"""Native-resolution captures through the sensor model + classical ISP front end.

``capture(scene_srgb, gain, ...)`` returns the display-referred image the ISP
produces *before* denoising, together with ground truth. These noisy images
are the common input for every denoiser (classical and neural), so all are
compared on identical data.
"""
from __future__ import annotations

import numpy as np

from camera_isp.pipeline import ISPConfig, run_isp
from camera_isp.synthetic.sensor_sim import CCM_TRUE, SensorModel, simulate_raw
from experiments.common import noise_profile

ILLUMS = [(0.55, 1.0, 0.62), (0.50, 1.0, 0.72), (0.82, 1.0, 0.36),
          (0.66, 1.0, 0.50), (0.45, 1.0, 0.85), (0.74, 1.0, 0.42)]


def capture(srgb: np.ndarray, gain: float, illum=(0.55, 1.0, 0.62), seed: int = 0,
            demosaic: str = "malvar") -> np.ndarray:
    h, w = srgb.shape[:2]
    model = SensorModel()
    model.spec = type(model.spec)(width=w, height=h)
    raw, truth = simulate_raw(srgb, illum, model, gain, np.random.default_rng(seed), shading=False)
    cfg = ISPConfig(spec=model.spec, noise_profile=noise_profile(), demosaic=demosaic,
                    ccm=CCM_TRUE, denoise="none")
    out, _ = run_isp(raw, cfg, truth["illuminant"], {"analog_gain": gain})
    return out
