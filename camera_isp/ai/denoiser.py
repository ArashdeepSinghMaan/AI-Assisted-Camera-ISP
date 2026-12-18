"""Compact noise-conditioned residual denoiser (DnCNN body + FFDNet-style
noise-level input).

Input : display RGB (B,3,H,W) and analog gain -> constant noise-level plane
Output: denoised RGB = input - predicted noise residual

Kept small (~60k parameters) so it trains on CPU and is a realistic edge
candidate; README's larger candidates (Restormer, NAFNet) are left as future
work.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def gain_to_level(gain: float | torch.Tensor):
    """Noise level proxy: display-domain noise std grows ~ sqrt(gain)."""
    return (gain ** 0.5) / 8.0


class TinyDnCNN(nn.Module):
    def __init__(self, depth: int = 8, width: int = 32):
        super().__init__()
        layers = [nn.Conv2d(4, width, 3, padding=1), nn.ReLU(inplace=True)]
        for _ in range(depth - 2):
            layers += [nn.Conv2d(width, width, 3, padding=1), nn.BatchNorm2d(width), nn.ReLU(inplace=True)]
        layers += [nn.Conv2d(width, 3, 3, padding=1)]
        self.body = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, level: torch.Tensor) -> torch.Tensor:
        # level: (B,1,1,1) broadcast to a plane
        lv = level.expand(-1, 1, x.shape[2], x.shape[3])
        return x - self.body(torch.cat([x, lv], 1))


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


@torch.no_grad()
def denoise_image(model: nn.Module, img: np.ndarray, gain: float) -> np.ndarray:
    model.eval()
    x = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))[None].float()
    lv = torch.full((1, 1, 1, 1), float(gain_to_level(gain)))
    return model(x, lv)[0].clamp(0, 1).numpy().transpose(1, 2, 0)
