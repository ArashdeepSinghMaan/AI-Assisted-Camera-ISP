import numpy as np

from camera_isp.isp.raw_stages import (apply_lens_shading, black_level_correct, calibrate_lens_shading_radial,
                                       correct_defects, estimate_black_level)
from camera_isp.raw.bayer import cfa_masks, merge_planes, mosaic, split_planes


def test_black_level_clips_negative():
    raw = np.array([[60, 64], [100, 1023]], np.uint16)
    out = black_level_correct(raw, 64, 1023)
    assert out.min() == 0 and np.isclose(out.max(), 1.0)
    assert np.isclose(out[1, 0], 36 / 959)


def test_black_level_per_site_and_estimate():
    dark = np.tile(np.array([[60, 62], [64, 66]], np.uint16), (8, 8))
    assert np.allclose(estimate_black_level(dark), [60, 62, 64, 66])
    out = black_level_correct(dark, estimate_black_level(dark), 1023)
    assert np.allclose(out, 0)


def test_split_merge_roundtrip():
    x = np.arange(64, dtype=np.float32).reshape(8, 8)
    assert np.array_equal(merge_planes(split_planes(x)), x)


def test_cfa_masks_partition():
    m = cfa_masks((4, 4), "GRBG")
    assert m.sum(0).max() == 1 and m[1].sum() == 8
    assert m[0][0, 1] and m[2][1, 0] and m[1][0, 0]


def test_defect_correction_hot_and_dead():
    rng = np.random.default_rng(0)
    x = 0.4 + 0.01 * rng.standard_normal((64, 64)).astype(np.float32)
    x[20, 20], x[33, 41] = 1.0, 0.0
    y, mask = correct_defects(x)
    assert mask[20, 20] and mask[33, 41] and mask.sum() == 2
    assert abs(y[20, 20] - 0.4) < 0.05 and abs(y[33, 41] - 0.4) < 0.05


def test_noise_aware_threshold_suppresses_false_positives():
    rng = np.random.default_rng(1)
    x = np.clip(0.3 + 0.05 * rng.standard_normal((128, 128)), 0, 1).astype(np.float32)
    naive = correct_defects(x)[1].sum()
    aware = correct_defects(x, noise_ab=(0.0, 0.05 ** 2))[1].sum()
    assert aware < naive and aware <= 2


def test_lens_shading_radial_recovers_vignetting():
    h, w = 256, 320
    yy, xx = np.mgrid[0:h, 0:w]
    r2 = ((xx - (w - 1) / 2) ** 2 + (yy - (h - 1) / 2) ** 2) / (((w - 1) / 2) ** 2 + ((h - 1) / 2) ** 2)
    flat = (0.6 / (1 + 0.3 * r2)).astype(np.float32)
    corrected = apply_lens_shading(flat, calibrate_lens_shading_radial(flat))
    assert corrected.std() / corrected.mean() < 0.01
