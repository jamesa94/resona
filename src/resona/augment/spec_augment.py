"""SpecAugment-style time and frequency masking.

These augmentations operate on log-mel spectrograms ``(..., n_mels, frames)`` and
zero out (or replace with the mean) contiguous bands along each axis. They are
cheap, label-free and form the backbone of the contrastive view generator.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class FrequencyMask(nn.Module):
    """Mask up to ``max_width`` consecutive mel bins, ``num_masks`` times."""

    def __init__(self, max_width: int = 8, num_masks: int = 1, *, fill: str = "mean") -> None:
        super().__init__()
        self.max_width = max_width
        self.num_masks = num_masks
        self.fill = fill

    def forward(self, spec: Tensor) -> Tensor:
        spec = spec.clone()
        n_mels = spec.shape[-2]
        fill_value = spec.mean() if self.fill == "mean" else 0.0
        for _ in range(self.num_masks):
            width = int(torch.randint(0, self.max_width + 1, (1,)).item())
            if width == 0 or width >= n_mels:
                continue
            start = int(torch.randint(0, n_mels - width, (1,)).item())
            spec[..., start : start + width, :] = fill_value
        return spec


class TimeMask(nn.Module):
    """Mask up to ``max_width`` consecutive time frames, ``num_masks`` times."""

    def __init__(self, max_width: int = 12, num_masks: int = 1, *, fill: str = "mean") -> None:
        super().__init__()
        self.max_width = max_width
        self.num_masks = num_masks
        self.fill = fill

    def forward(self, spec: Tensor) -> Tensor:
        spec = spec.clone()
        frames = spec.shape[-1]
        fill_value = spec.mean() if self.fill == "mean" else 0.0
        for _ in range(self.num_masks):
            width = int(torch.randint(0, self.max_width + 1, (1,)).item())
            if width == 0 or width >= frames:
                continue
            start = int(torch.randint(0, frames - width, (1,)).item())
            spec[..., start : start + width] = fill_value
        return spec


class SpecAugment(nn.Module):
    """Convenience wrapper applying frequency then time masking."""

    def __init__(
        self,
        *,
        freq_width: int = 8,
        time_width: int = 12,
        n_freq_masks: int = 1,
        n_time_masks: int = 1,
    ) -> None:
        super().__init__()
        self.freq = FrequencyMask(freq_width, n_freq_masks)
        self.time = TimeMask(time_width, n_time_masks)

    def forward(self, spec: Tensor) -> Tensor:
        return self.time(self.freq(spec))
