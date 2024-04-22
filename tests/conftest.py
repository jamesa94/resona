"""Shared fixtures: deterministic seeds and small tensors keep tests fast."""

from __future__ import annotations

import pytest
import torch


@pytest.fixture(autouse=True)
def _seed() -> None:
    torch.manual_seed(1234)


@pytest.fixture
def waveform() -> torch.Tensor:
    # 0.96 s at 16 kHz -> 96 frames with a 160-sample hop.
    return torch.randn(2, 15_360)


@pytest.fixture
def spectrogram() -> torch.Tensor:
    return torch.randn(2, 1, 64, 96)
