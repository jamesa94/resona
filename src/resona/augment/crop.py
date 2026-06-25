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
    """Scale-and-crop augmentation operating on ``(F, T)`` spectrograms."""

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
        squeeze_batch = spec.dim() == 2
        if squeeze_batch:
            spec = spec.unsqueeze(0)
        x = spec.unsqueeze(1)  # (B, 1, F, T)
        _, _, f, t = x.shape

        new_f = max(1, round(f * self._rand(*self.freq_scale)))
        new_t = max(1, round(t * self._rand(*self.time_scale)))
        resized = F.interpolate(x, size=(new_f, new_t), mode="bilinear", align_corners=False)

        pad_f = max(0, f - new_f)
        pad_t = max(0, t - new_t)
        resized = F.pad(resized, (0, pad_t, 0, pad_f), mode="replicate")
        off_f = int(torch.randint(0, resized.shape[-2] - f + 1, (1,)).item())
        off_t = int(torch.randint(0, resized.shape[-1] - t + 1, (1,)).item())
        out = resized[..., off_f : off_f + f, off_t : off_t + t]

        out = out.squeeze(1)
        return out.squeeze(0) if squeeze_batch else out
