import numpy as np

from camera_isp.isp import rgb_stages as rgb


def test_srgb_roundtrip():
    x = np.linspace(0, 1, 101, dtype=np.float32)
    assert np.allclose(rgb.srgb_eotf(rgb.srgb_oetf(x)), x, atol=1e-5)


def test_ycbcr_roundtrip():
    x = np.random.default_rng(0).random((8, 8, 3)).astype(np.float32)
    assert np.allclose(rgb.ycbcr_to_rgb(rgb.rgb_to_ycbcr(x)), x, atol=1e-5)


def test_gray_world_recovers_cast():
    rng = np.random.default_rng(0)
    scene = rng.random((64, 64, 3)).astype(np.float32) * 0.8
    ill = np.array([0.6, 1.0, 0.4])
    est = rgb.wb_gray_world(scene * ill)
    assert rgb.angular_error_deg(est, ill) < 2.0


def test_white_balance_neutralises():
    ill = np.array([0.5, 1.0, 0.7], np.float32)
    grey = np.full((4, 4, 3), 0.3, np.float32) * ill
    out = rgb.apply_white_balance(grey, ill)
    assert np.allclose(out, 0.3)


def test_fit_ccm_white_preserving():
    rng = np.random.default_rng(0)
    M = np.array([[1.4, -0.3, -0.1], [-0.2, 1.3, -0.1], [0.0, -0.4, 1.4]])
    src = rng.random((24, 3))
    fit = rgb.fit_ccm(src, src @ M.T, white_preserving=True)
    assert np.allclose(fit, M, atol=1e-8)
    assert np.allclose(fit.sum(1), 1)


def test_tone_mappers_bounded():
    x = np.random.default_rng(0).random((16, 16, 3)).astype(np.float32) * 8
    for f in (rgb.tone_map_reinhard, rgb.tone_map_filmic):
        y = f(x)
        assert y.min() >= 0 and y.max() <= 1


def test_denoise_reduces_noise():
    rng = np.random.default_rng(0)
    clean = np.full((64, 64, 3), 0.5, np.float32)
    noisy = np.clip(clean + 0.05 * rng.standard_normal(clean.shape), 0, 1).astype(np.float32)
    for f in (rgb.denoise_nlm_ycc, rgb.denoise_bilateral, rgb.denoise_gaussian):
        assert np.std(f(noisy) - clean) < np.std(noisy - clean)
