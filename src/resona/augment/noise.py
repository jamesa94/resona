"""Additive noise and gain jitter augmentations."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class GaussianNoise(nn.Module):
    """Add zero-mean Gaussian noise with a random standard deviation."""

    def __init__(self, max_std: float = 0.1) -> None:
        super().__init__()
        self.max_std = max_std

    def forward(self, spec: Tensor) -> Tensor:
        std = float(torch.rand(1).item()) * self.max_std
        return spec + torch.randn_like(spec) * std


class RandomGain(nn.Module):
    """Scale the (log) spectrogram by a random additive offset in dB-like units."""

    def __init__(self, max_gain: float = 0.5) -> None:
        super().__init__()
        self.max_gain = max_gain

    def forward(self, spec: Tensor) -> Tensor:
        gain = (float(torch.rand(1).item()) * 2.0 - 1.0) * self.max_gain
        return spec + gain
