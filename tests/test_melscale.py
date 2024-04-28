from __future__ import annotations

import math

import torch

from resona.frontend.melscale import hz_to_mel, mel_to_hz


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
