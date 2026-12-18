"""Phase 9: deployment benchmark on this CPU (2 cores, no GPU).

Compares PyTorch eager, ONNX Runtime FP32 and ONNX Runtime static INT8 for the
trained denoiser: latency (512x512 and full 3264x2448), model size, and the
image-quality cost of quantisation on the held-out evaluation captures.
FP16 and TensorRT need a GPU/NPU target and are not measured here.
"""
from __future__ import annotations

import os
import platform
import time

import numpy as np
import torch

from camera_isp.ai.denoiser import TinyDnCNN, gain_to_level
from camera_isp.deployment.onnx_export import export_onnx, ort_session, quantize_int8, run_session, run_tiled
from camera_isp.evaluation.metrics import psnr
from experiments.common import EVAL_SCENES, ISO_GAINS, RESULTS, TRAIN_SCENES, load_scene, save_json
from experiments.detail_set import ILLUMS, capture

MODELS = RESULTS.parent / "models"
torch.set_num_threads(2)


def timeit(fn, reps):
    fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); ts.append(1000 * (time.perf_counter() - t0))
    return float(np.median(ts))


def main():
    model = TinyDnCNN(); model.load_state_dict(torch.load(MODELS / "tiny_dncnn.pt")); model.eval()
    fp32 = export_onnx(model, MODELS / "tiny_dncnn_fp32.onnx")

    # calibration data from TRAINING scenes only
    calib = []
    for k, (scene, loader) in enumerate(list(TRAIN_SCENES.items())[:4]):
        gt = load_scene(loader)[:256, :256]
        for g in ISO_GAINS.values():
            n = capture(gt, g, ILLUMS[k % 6], seed=50_000 + k)
            calib.append({"image": np.ascontiguousarray(n.transpose(2, 0, 1))[None].astype(np.float32),
                          "level": np.full((1, 1, 1, 1), gain_to_level(g), np.float32)})
    int8 = quantize_int8(fp32, MODELS / "tiny_dncnn_int8.onnx", calib)
    s32, s8 = ort_session(fp32), ort_session(int8)

    caps = np.load(RESULTS / "classical" / "noisy_eval_captures.npz")
    quality = []
    for iso, g in ISO_GAINS.items():
        for scene, loader in EVAL_SCENES.items():
            gt = load_scene(loader)
            noisy = caps[f"{scene}_{iso}"].astype(np.float32)
            with torch.no_grad():
                pt = model(torch.from_numpy(np.ascontiguousarray(noisy.transpose(2, 0, 1)))[None],
                           torch.full((1, 1, 1, 1), gain_to_level(g)))[0].clamp(0, 1).numpy().transpose(1, 2, 0)
            o32 = run_session(s32, noisy, gain_to_level(g))
            o8 = run_session(s8, noisy, gain_to_level(g))
            quality.append({"iso": iso, "scene": scene, "psnr_pytorch": psnr(pt, gt), "psnr_onnx_fp32": psnr(o32, gt),
                            "psnr_onnx_int8": psnr(o8, gt), "max_abs_diff_fp32_vs_pytorch": float(np.abs(o32 - pt).max())})

    lat = {}
    img = np.random.default_rng(0).random((512, 512, 3), dtype=np.float32)
    xt = torch.from_numpy(img.transpose(2, 0, 1).copy())[None]
    lv = torch.full((1, 1, 1, 1), 0.25)

    def torch_fn(a):
        with torch.no_grad():
            t = torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1)))[None]
            return model(t, lv)[0].numpy().transpose(1, 2, 0)
    with torch.no_grad():
        lat["512x512"] = {
            "pytorch_eager_fp32_ms": timeit(lambda: model(xt, lv), 10),
            "onnxruntime_fp32_ms": timeit(lambda: run_session(s32, img, 0.25), 10),
            "onnxruntime_int8_ms": timeit(lambda: run_session(s8, img, 0.25), 10),
        }
    print("512x512", lat["512x512"], flush=True)
    full = np.random.default_rng(1).random((2448, 3264, 3), dtype=np.float32)
    # tiled: whole-frame activations (8 MP x 32 ch x fp32 ~ 1 GB/layer) exceed this machine's memory
    lat["3264x2448_tiled512_overlap16"] = {
        "pytorch_eager_fp32_ms": timeit(lambda: run_tiled(torch_fn, full), 1),
        "onnxruntime_fp32_ms": timeit(lambda: run_tiled(lambda a: run_session(s32, a, 0.25), full), 1),
        "onnxruntime_int8_ms": timeit(lambda: run_tiled(lambda a: run_session(s8, a, 0.25), full), 1),
    }
    print("full", lat["3264x2448_tiled512_overlap16"], flush=True)
    # tiling must not change the result
    small = full[:700, :900]
    lat["tiling_max_abs_diff_vs_whole"] = float(np.abs(run_tiled(lambda a: run_session(s32, a, 0.25), small, 256)
                                                        - run_session(s32, small, 0.25)).max())

    res = {
        "hardware": {"cpu": platform.processor() or platform.machine(), "cores": os.cpu_count(), "gpu": None,
                     "onnxruntime_provider": "CPUExecutionProvider", "threads": 2},
        "model_size_kb": {"fp32_onnx": fp32.stat().st_size / 1024, "int8_onnx": int8.stat().st_size / 1024},
        "latency_median": lat,
        "quality": quality,
        "mean_psnr": {k: float(np.mean([q[k] for q in quality]))
                      for k in ("psnr_pytorch", "psnr_onnx_fp32", "psnr_onnx_int8")},
        "not_measured": ["FP16 (no GPU/NPU)", "TensorRT (no NVIDIA GPU)", "C++ runtime"],
    }
    save_json(res, RESULTS / "deployment" / "benchmark.json")
    print(res["model_size_kb"], res["mean_psnr"])


if __name__ == "__main__":
    main()
