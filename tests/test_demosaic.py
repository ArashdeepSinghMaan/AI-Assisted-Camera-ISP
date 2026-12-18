import numpy as np
import pytest
import skimage.data as skd

from camera_isp.evaluation.metrics import psnr
from camera_isp.isp.demosaicing import METHODS, demosaic
from camera_isp.raw.bayer import PATTERNS, mosaic

IMG = skd.astronaut()[:256, :256].astype(np.float32) / 255


@pytest.mark.parametrize("pattern", PATTERNS)
@pytest.mark.parametrize("method", list(METHODS))
def test_demosaic_all_patterns(pattern, method):
    """Guards the OpenCV Bayer-code mapping and pattern handling."""
    out = demosaic(mosaic(IMG, pattern), pattern, method)
    assert out.shape == IMG.shape
    assert psnr(out, IMG) > 27


def test_malvar_beats_bilinear():
    cfa = mosaic(IMG, "GRBG")
    assert psnr(demosaic(cfa, "GRBG", "malvar"), IMG) > psnr(demosaic(cfa, "GRBG", "bilinear"), IMG) + 2


def test_flat_field_preserved():
    flat = np.full((32, 32, 3), [0.2, 0.5, 0.8], np.float32)
    for m in ("bilinear", "malvar"):
        assert np.allclose(demosaic(mosaic(flat, "GRBG"), "GRBG", m)[4:-4, 4:-4], flat[4:-4, 4:-4], atol=1e-5)
