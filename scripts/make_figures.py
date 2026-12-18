"""Render summary charts from results/*.json into results/figures/."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = Path(__file__).resolve().parents[1] / "results"
FIG = R / "figures"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
TEXT, TEXT2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"

plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "figure.dpi": 150})


def denoise_chart():
    s = json.loads((R / "ai/denoise_psnr_summary.json").read_text())
    order = [("none", "No denoising"), ("gaussian_s1", "Gaussian σ=1"), ("chroma_only", "Chroma-only blur"),
             ("nlm_fixed_h6", "NLM, fixed h=6"), ("nlm_adaptive", "NLM, gain-adaptive"), ("tiny_dncnn", "TinyDnCNN (neural)")]
    isos = ["100", "400", "1600", "6400"]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for i, (k, lab) in enumerate(order):
        ax.plot(range(4), [s[k][iso] for iso in isos], color=SERIES[i], lw=2, marker="o", ms=5,
                markeredgecolor="white", markeredgewidth=1.5, label=lab)
    ax.set_xticks(range(4), [f"ISO {i}" for i in isos])
    ax.set_ylabel("PSNR vs ground truth (dB)")
    ax.set_title("Denoising on held-out scenes (mean of 3)", color=TEXT, loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    fig.tight_layout(); fig.savefig(FIG / "chart_denoise_psnr_vs_iso.png"); plt.close(fig)


def demosaic_chart():
    r = json.loads((R / "classical/04_demosaicing.json").read_text())
    d = defaultdict(list)
    for x in r["per_scene"]:
        d[x["method"]].append(x["psnr"])
    names = {"bilinear": "Bilinear", "opencv": "OpenCV bilinear", "opencv_ea": "OpenCV edge-aware",
             "malvar": "Malvar-He-Cutler", "opencv_vng": "OpenCV VNG (8-bit)"}
    items = sorted(((names[k], np.mean(v)) for k, v in d.items()), key=lambda t: t[1])
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    ax.barh([n for n, _ in items], [v for _, v in items], color=SERIES[0], height=0.55)
    for i, (_, v) in enumerate(items):
        ax.text(v + 0.1, i, f"{v:.2f} dB", va="center", color=TEXT, fontsize=8.5)
    ax.set_xlim(28, 37); ax.grid(axis="y", visible=False)
    ax.set_xlabel("PSNR (dB), noise-free mosaic, 3 scenes")
    ax.set_title("Demosaicing quality", color=TEXT, loc="left", fontsize=11)
    fig.tight_layout(); fig.savefig(FIG / "chart_demosaic_psnr.png"); plt.close(fig)


def wb_chart():
    r = json.loads((R / "classical/05_white_balance.json").read_text())["summary"]
    names = {"gray_world": "Gray World", "white_patch": "White Patch (p99)",
             "shades_of_gray": "Shades of Gray (p=6)", "gray_edge": "Gray Edge"}
    items = sorted(((names[k], v["median"], v["mean"]) for k, v in r.items()), key=lambda t: -t[1])
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    y = np.arange(len(items))
    ax.barh(y + 0.17, [m for _, m, _ in items], 0.32, color=SERIES[0], label="Median")
    ax.barh(y - 0.17, [m for _, _, m in items], 0.32, color=SERIES[1], label="Mean")
    ax.set_yticks(y, [n for n, *_ in items]); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Angular error (degrees, lower is better), n=60")
    ax.set_title("White-balance illuminant estimation", color=TEXT, loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.tight_layout(); fig.savefig(FIG / "chart_white_balance.png"); plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    demosaic_chart(); wb_chart(); denoise_chart()
