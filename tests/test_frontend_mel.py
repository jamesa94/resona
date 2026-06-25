from __future__ import annotations

import torch

from resona.frontend.mel import LogMelSpectrogram


def test_logmel_output_shape(waveform):
    front = LogMelSpectrogram(n_mels=64, hop_length=160)
    mel = front(waveform)
    assert mel.shape[0] == 2
    assert mel.shape[1] == 64
    assert mel.shape[2] == 97  # center padding -> T//hop + 1


def test_logmel_handles_single_waveform():
    front = LogMelSpectrogram(n_mels=32)
    mel = front(torch.randn(8000))
    assert mel.dim() == 2
    assert mel.shape[0] == 32


def test_logmel_is_finite():
    front = LogMelSpectrogram(n_mels=40)
    mel = front(torch.randn(4, 16_000))
    assert torch.isfinite(mel).all()


def test_logmel_buffers_move_with_module():
    front = LogMelSpectrogram(n_mels=16)
    front = front.to(torch.float64)
    mel = front(torch.randn(2, 8000, dtype=torch.float64))
    assert mel.dtype == torch.float64
