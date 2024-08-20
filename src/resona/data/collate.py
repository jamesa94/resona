"""Collate helpers that crop/pad variable-length clips to a fixed size."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor


def fix_length(wave: Tensor, length: int) -> Tensor:
    """Crop or zero-pad a 1-D waveform to exactly ``length`` samples."""
    n = wave.shape[-1]
    if n == length:
        return wave
    if n > length:
        start = int(torch.randint(0, n - length + 1, (1,)).item())
        return wave[..., start : start + length]
    pad = length - n
    return torch.nn.functional.pad(wave, (0, pad))


def waveform_collate(batch: Sequence[Tensor], *, length: int | None = None) -> Tensor:
    """Stack waveforms into ``(B, T)``, fixing length to the shortest if needed."""
    if length is None:
        length = min(w.shape[-1] for w in batch)
    return torch.stack([fix_length(w, length) for w in batch], dim=0)
