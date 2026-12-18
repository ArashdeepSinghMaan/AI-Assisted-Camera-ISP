import numpy as np
import skimage.data as skd

from camera_isp.evaluation.metrics import psnr
from camera_isp.io.raw_reader import RawSpec
from camera_isp.pipeline import ISPConfig, run_isp
from camera_isp.synthetic.sensor_sim import CCM_TRUE, SensorModel, simulate_raw


def test_end_to_end_iso100():
    img = skd.astronaut()[:256, :256].astype(np.float32) / 255
    model = SensorModel(spec=RawSpec(width=256, height=256))
    raw, truth = simulate_raw(img, (0.6, 1.0, 0.5), model, 1.0, np.random.default_rng(0), shading=False)
    assert raw.dtype == np.uint16 and raw.max() <= 1023
    out, timings = run_isp(raw, ISPConfig(spec=model.spec, ccm=CCM_TRUE, denoise="nlm", denoise_strength=3),
                           truth["illuminant"], {"analog_gain": 1.0})
    assert out.shape == img.shape
    assert psnr(out, img) > 27  # measured ~28.5 dB on this crop (1.12 um pixel noise at ISO100)
    assert {"black_level", "dead_pixel", "demosaic", "white_balance", "denoise"} <= set(timings)
