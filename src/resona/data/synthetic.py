"""Synthetic waveform dataset.

A deterministic generator of mixtures of sine tones plus noise. It exists so the
examples, tests and CI can exercise the full pipeline without downloading any
audio, while still producing signals with real spectral structure.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor
from torch.utils.data import Dataset


class SyntheticTones(Dataset):
    """Random mixtures of harmonic tones.

    Each item is a 1-D waveform of ``num_samples`` samples. The fundamental
    frequency is drawn deterministically from the item index so the dataset is
    reproducible across runs.
    """

    def __init__(
        self,
        *,
        num_items: int = 64,
        sample_rate: int = 16_000,
        duration: float = 0.96,
        num_partials: int = 3,
        noise_level: float = 0.01,
        seed: int = 0,
    ) -> None:
        self.num_items = num_items
        self.sample_rate = sample_rate
        self.num_samples = round(sample_rate * duration)
        self.num_partials = num_partials
        self.noise_level = noise_level
        self.seed = seed

    def __len__(self) -> int:
        return self.num_items

    def __getitem__(self, index: int) -> Tensor:
        if not 0 <= index < self.num_items:
            raise IndexError(index)
        gen = torch.Generator().manual_seed(self.seed * 100_003 + index)
        t = torch.arange(self.num_samples, dtype=torch.float32) / self.sample_rate

        f0 = 110.0 * (2.0 ** (float(torch.rand(1, generator=gen).item()) * 3.0))
        wave = torch.zeros(self.num_samples)
        for k in range(1, self.num_partials + 1):
            amp = 1.0 / k
            phase = float(torch.rand(1, generator=gen).item()) * 2.0 * math.pi
            wave += amp * torch.sin(2.0 * math.pi * f0 * k * t + phase)

        wave += torch.randn(self.num_samples, generator=gen) * self.noise_level
        peak = wave.abs().max().clamp(min=1e-8)
        return wave / peak
