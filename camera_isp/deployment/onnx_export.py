"""PyTorch -> ONNX export and ONNX Runtime FP32 / INT8 (static, QDQ) helpers."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


def export_onnx(model: torch.nn.Module, path: Path, opset: int = 17) -> Path:
    model.eval()
    x = torch.rand(1, 3, 128, 128)
    lv = torch.full((1, 1, 1, 1), 0.25)
    torch.onnx.export(model, (x, lv), str(path), input_names=["image", "level"], output_names=["denoised"],
                      dynamic_axes={"image": {0: "b", 2: "h", 3: "w"}, "denoised": {0: "b", 2: "h", 3: "w"},
                                    "level": {0: "b"}},
                      opset_version=opset, dynamo=False)
    return path


def ort_session(path: Path, threads: int = 2):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def quantize_int8(fp32_path: Path, int8_path: Path, calib_batches: list[dict]) -> Path:
    from onnxruntime.quantization import (CalibrationDataReader, QuantFormat, QuantType, quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):
        def __init__(self, batches):
            self.it = iter(batches)

        def get_next(self):
            return next(self.it, None)

    pre = int8_path.with_suffix(".pre.onnx")
    quant_pre_process(str(fp32_path), str(pre))
    quantize_static(str(pre), str(int8_path), Reader(calib_batches), quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=True)
    pre.unlink(missing_ok=True)
    return int8_path


def run_session(sess, img: np.ndarray, level: float) -> np.ndarray:
    x = np.ascontiguousarray(img.transpose(2, 0, 1))[None].astype(np.float32)
    out = sess.run(None, {"image": x, "level": np.full((1, 1, 1, 1), level, np.float32)})[0]
    return np.clip(out[0].transpose(1, 2, 0), 0, 1)


def run_tiled(fn, img: np.ndarray, tile: int = 512, pad: int = 16) -> np.ndarray:
    """Run an image->image function on overlapping tiles (bounded memory).

    The receptive field of an 8-layer 3x3 network is 17 px, so a 16 px
    overlap makes tiled output identical to whole-image output away from
    the frame border.
    """
    h, w = img.shape[:2]
    out = np.empty_like(img)
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            y0, x0 = max(y - pad, 0), max(x - pad, 0)
            y1, x1 = min(y + tile + pad, h), min(x + tile + pad, w)
            res = fn(img[y0:y1, x0:x1])
            out[y:min(y + tile, h), x:min(x + tile, w)] = res[y - y0:y - y0 + min(tile, h - y),
                                                             x - x0:x - x0 + min(tile, w - x)]
    return out
