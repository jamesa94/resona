"""Spectrogram shape adjustment shared by the trainer and the embedder."""

from __future__ import annotations

import torch
from torch import Tensor


def match_spec_shape(spec: Tensor, shape: tuple[int, int]) -> Tensor:
    """Centre/right crop or zero-pad a ``(B, 1, F, T)`` spectrogram to ``shape``.

    Encoders bake in a fixed patch grid, so any spectrogram fed to them must have
    the exact ``(freq, time)`` extent. Cropping the tail and padding with zeros is
    the least surprising way to coerce clips of slightly different length.
    """
    target_f, target_t = shape
    f, t = spec.shape[-2], spec.shape[-1]
    if f > target_f:
        spec = spec[..., :target_f, :]
    elif f < target_f:
        spec = torch.nn.functional.pad(spec, (0, 0, 0, target_f - f))
    if t > target_t:
        spec = spec[..., :target_t]
    elif t < target_t:
        spec = torch.nn.functional.pad(spec, (0, target_t - t))
    return spec
