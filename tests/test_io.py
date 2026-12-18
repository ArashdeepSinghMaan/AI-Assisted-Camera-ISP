import numpy as np
import pytest

from camera_isp.io import metadata_reader as mr
from camera_isp.io.raw_reader import RawSpec, RawValidationError, read_plain16, validate_raw, write_plain16

SPEC = RawSpec(width=64, height=48)


def test_plain16_roundtrip(tmp_path):
    raw = np.random.default_rng(0).integers(0, 1024, (48, 64)).astype(np.uint16)
    write_plain16(tmp_path / "f.plain16", raw)
    assert np.array_equal(read_plain16(tmp_path / "f.plain16", SPEC), raw)


def test_wrong_size_rejected(tmp_path):
    np.zeros(10, np.uint16).tofile(tmp_path / "bad.plain16")
    with pytest.raises(RawValidationError):
        read_plain16(tmp_path / "bad.plain16", SPEC)


@pytest.mark.parametrize("arr", [np.zeros((48, 64), np.float32), np.full((48, 64), 4000, np.uint16),
                                 np.zeros((47, 64), np.uint16)])
def test_validation_rejects(arr):
    with pytest.raises(RawValidationError):
        validate_raw(arr, SPEC)


def test_sidecars(tmp_path):
    mr.write_white_point(tmp_path / "a.wp", np.array([0.5, 1.0, 0.7]))
    assert np.allclose(mr.read_white_point(tmp_path / "a.wp"), [0.5, 1, 0.7])
    M = np.arange(9.0).reshape(3, 3)
    mr.write_ccm(tmp_path / "a.ccm", M)
    assert np.allclose(mr.read_ccm(tmp_path / "a.ccm"), M)
    mr.write_meta(tmp_path / "a.meta", {"iso": 400, "sensor": "IMX135"})
    meta = mr.read_meta(tmp_path / "a.meta")
    assert meta["iso"] == 400 and meta["sensor"] == "IMX135"
