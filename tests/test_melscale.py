from __future__ import annotations

import math

import torch

from resona.frontend.melscale import hz_to_mel, mel_filterbank, mel_to_hz


def test_hz_mel_roundtrip_slaney():
    for hz in [0.0, 100.0, 440.0, 1000.0, 4000.0]:
        mel = hz_to_mel(hz)
        back = mel_to_hz(torch.tensor([mel])).item()
        assert math.isclose(back, hz, rel_tol=1e-4, abs_tol=1e-3)


def test_hz_mel_roundtrip_htk():
    for hz in [50.0, 500.0, 8000.0]:
        mel = hz_to_mel(hz, htk=True)
        back = mel_to_hz(torch.tensor([mel]), htk=True).item()
        assert math.isclose(back, hz, rel_tol=1e-4)


def test_filterbank_shape_and_nonneg():
    fb = mel_filterbank(n_mels=64, n_fft=1024, sample_rate=16_000)
    assert fb.shape == (64, 513)
    assert torch.all(fb >= 0)


def test_filterbank_rejects_high_fmax():
    try:
        mel_filterbank(n_mels=8, n_fft=256, sample_rate=16_000, f_max=20_000)
    except ValueError:
        return
    raise AssertionError("expected ValueError for f_max above Nyquist")


def test_filterbank_unknown_norm():
    try:
        mel_filterbank(n_mels=8, n_fft=256, sample_rate=16_000, norm="bogus")
    except ValueError:
        return
    raise AssertionError("expected ValueError for unknown norm")
