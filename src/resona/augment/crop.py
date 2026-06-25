"""Random resized crop for spectrograms.

A virtual canvas larger than the input is imagined, a random window is cropped
from it and resized back to the original shape with bilinear interpolation. This
introduces scale and translation invariance along both the time and frequency
axes without changing the tensor shape downstream.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class RandomResizeCrop(nn.Module):
    """Scale-and-crop augmentation operating on ``(..., F, T)`` spectrograms."""

    def __init__(
        self,
        *,
        freq_scale: tuple[float, float] = (0.6, 1.5),
        time_scale: tuple[float, float] = (0.6, 1.5),
    ) -> None:
        super().__init__()
        self.freq_scale = freq_scale
        self.time_scale = time_scale

    def _rand(self, low: float, high: float) -> float:
        return low + (high - low) * float(torch.rand(1).item())

    def forward(self, spec: Tensor) -> Tensor:
        if spec.dim() < 2:
            raise ValueError("RandomResizeCrop expects at least 2 dims (..., F, T)")
        f, t = spec.shape[-2], spec.shape[-1]
        leading = spec.shape[:-2]
        # Collapse every leading dim into the batch axis so a single
        # ``interpolate`` call handles waveforms, specs and (B, 1, F, T) tensors.
        x = spec.reshape(-1, 1, f, t)

        new_f = max(1, round(f * self._rand(*self.freq_scale)))
        new_t = max(1, round(t * self._rand(*self.time_scale)))
        resized = F.interpolate(x, size=(new_f, new_t), mode="bilinear", align_corners=False)

        # Pad if the resized canvas is smaller, then crop a random F x T window.
        pad_f = max(0, f - new_f)
        pad_t = max(0, t - new_t)
        resized = F.pad(resized, (0, pad_t, 0, pad_f), mode="replicate")
        off_f = int(torch.randint(0, resized.shape[-2] - f + 1, (1,)).item())
        off_t = int(torch.randint(0, resized.shape[-1] - t + 1, (1,)).item())
        out = resized[..., off_f : off_f + f, off_t : off_t + t]

        return out.reshape(*leading, f, t)
