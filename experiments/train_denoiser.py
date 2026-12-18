"""Phase 5: train the neural denoiser on TRAINING scenes, evaluate on the
held-out evaluation captures produced by run_classical (identical inputs to
the classical denoisers).
"""
from __future__ import annotations

import json
import time

import numpy as np
import torch

from camera_isp.ai.denoiser import TinyDnCNN, denoise_image, gain_to_level, n_params
from camera_isp.evaluation.metrics import psnr, ssim
from experiments.common import EVAL_SCENES, ISO_GAINS, RESULTS, TRAIN_SCENES, load_scene, save_json
from experiments.detail_set import ILLUMS, capture

OUT = RESULTS / "ai"
MODELS = RESULTS.parent / "models"
torch.manual_seed(0)
torch.set_num_threads(2)


def build_training_pairs(seeds_per_gain: int = 2):
    pairs = []
    for k, (scene, loader) in enumerate(TRAIN_SCENES.items()):
        gt = load_scene(loader)
        if max(gt.shape[:2]) > 800:
            gt = gt[:600, :800]
        for g in ISO_GAINS.values():
            for s in range(seeds_per_gain):
                noisy = capture(gt, g, ILLUMS[(k + s) % 6], seed=10_000 + 97 * k + 13 * s + int(g))
                pairs.append((noisy.astype(np.float32), gt, g))
    return pairs


def sample_batch(pairs, rng, bs=32, ps=48):
    xs, ys, ls = [], [], []
    for _ in range(bs):
        n, c, g = pairs[rng.integers(len(pairs))]
        h, w = c.shape[:2]
        y0, x0 = rng.integers(0, h - ps), rng.integers(0, w - ps)
        a, b = n[y0:y0 + ps, x0:x0 + ps], c[y0:y0 + ps, x0:x0 + ps]
        if rng.random() < 0.5:
            a, b = a[:, ::-1], b[:, ::-1]
        if rng.random() < 0.5:
            a, b = a[::-1], b[::-1]
        xs.append(a.transpose(2, 0, 1)); ys.append(b.transpose(2, 0, 1)); ls.append(gain_to_level(g))
    t = lambda v: torch.from_numpy(np.ascontiguousarray(np.stack(v))).float()
    return t(xs), t(ys), torch.tensor(ls, dtype=torch.float32).view(-1, 1, 1, 1)


def train(steps: int = 2500, lr: float = 2e-3):
    t0 = time.time()
    pairs = build_training_pairs()
    print(f"built {len(pairs)} training pairs in {time.time() - t0:.0f}s", flush=True)
    model = TinyDnCNN()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    rng = np.random.default_rng(0)
    log = []
    t0 = time.time()
    for it in range(1, steps + 1):
        model.train()
        x, y, lv = sample_batch(pairs, rng)
        loss = torch.nn.functional.l1_loss(model(x, lv), y)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if it % 100 == 0:
            log.append({"step": it, "l1": float(loss), "elapsed_s": time.time() - t0})
            print(log[-1], flush=True)
    MODELS.mkdir(exist_ok=True)
    torch.save(model.state_dict(), MODELS / "tiny_dncnn.pt")
    save_json({"steps": steps, "batch": 32, "patch": 48, "lr": lr, "params": n_params(model),
               "train_pairs": len(pairs), "train_scenes": list(TRAIN_SCENES), "log": log,
               "train_time_s": time.time() - t0}, OUT / "train_log.json")
    return model


def evaluate(model):
    caps = np.load(RESULTS / "classical" / "noisy_eval_captures.npz")
    classical = json.loads((RESULTS / "classical" / "07b_denoising.json").read_text())["rows"]
    rows = []
    for iso, g in ISO_GAINS.items():
        for scene, loader in EVAL_SCENES.items():
            gt = load_scene(loader)
            noisy = caps[f"{scene}_{iso}"].astype(np.float32)
            t0 = time.perf_counter(); out = denoise_image(model, noisy, g); dt = time.perf_counter() - t0
            rows.append({"iso": iso, "scene": scene, "method": "tiny_dncnn", "psnr": psnr(out, gt),
                         "ssim": ssim(out, gt), "ms": 1000 * dt})
            if scene == "chelsea" and iso == 1600:
                from experiments.run_classical import save_png, FIG
                save_png(FIG / "denoise_iso1600_tiny_dncnn.png", out[60:220, 140:300])
    save_json({"rows": rows}, OUT / "denoise_eval.json")
    # merged comparison table
    allrows = classical + rows
    table = {}
    for r in allrows:
        table.setdefault(r["method"], {}).setdefault(r["iso"], []).append(r["psnr"])
    summary = {m: {str(i): float(np.mean(v)) for i, v in d.items()} for m, d in table.items()}
    save_json(summary, OUT / "denoise_psnr_summary.json")
    for m, d in summary.items():
        print(f"{m:16s}", " ".join(f"{d[k]:6.2f}" for k in sorted(d, key=int)))
    return rows


if __name__ == "__main__":
    evaluate(train())
