"""Log-space mixup with a FIFO memory bank.

Mixing a spectrogram with a randomly stored past sample (in linear space, hence
the ``exp``/``log`` sandwich) is a strong, content-preserving augmentation for
self-supervised audio. The memory bank means we mix against a diverse pool
rather than only the current mini-batch.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


def log_mixup_exp(a: Tensor, b: Tensor, alpha: float) -> Tensor:
    """Mix two log-domain spectrograms as a convex sum in linear space."""
    linear = alpha * a.exp() + (1.0 - alpha) * b.exp()
    return torch.log(linear + 1e-6)


class MixupBank(nn.Module):
    """Mixup augmentation backed by a rolling memory of past spectrograms."""

    def __init__(self, *, ratio: float = 0.4, memory_size: int = 256) -> None:
        super().__init__()
        self.ratio = ratio
        self.memory_size = memory_size
        self._memory: list[Tensor] = []

    def _store(self, spec: Tensor) -> None:
        self._memory.append(spec.detach().clone())
        if len(self._memory) > self.memory_size:
            self._memory.pop(0)

    def forward(self, spec: Tensor) -> Tensor:
        """Mix ``spec`` with a random stored sample, then remember ``spec``."""
        if self._memory:
            idx = int(torch.randint(0, len(self._memory), (1,)).item())
            partner = self._memory[idx].to(spec.device)
            if partner.shape == spec.shape:
                alpha = 1.0 - float(torch.rand(1).item()) * self.ratio
                spec = log_mixup_exp(spec, partner, alpha)
        self._store(spec)
        return spec
