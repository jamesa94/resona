from __future__ import annotations

import torch

from resona.augment.crop import RandomResizeCrop
from resona.augment.mixup import MixupBank, log_mixup_exp
from resona.augment.noise import GaussianNoise, RandomGain
from resona.augment.spec_augment import FrequencyMask, SpecAugment, TimeMask
from resona.augment.views import TwoView


def test_spec_augment_preserves_shape(spectrogram):
    aug = SpecAugment()
    out = aug(spectrogram)
    assert out.shape == spectrogram.shape


def test_freq_and_time_masks(spectrogram):
    assert FrequencyMask(8, 2)(spectrogram).shape == spectrogram.shape
    assert TimeMask(8, 2)(spectrogram).shape == spectrogram.shape


def test_random_resize_crop_keeps_shape(spectrogram):
    out = RandomResizeCrop()(spectrogram.squeeze(1))
    assert out.shape == (2, 64, 96)


def test_mixup_bank_shape_and_memory():
    bank = MixupBank(ratio=0.4, memory_size=4)
    spec = torch.randn(1, 32, 32)
    for _ in range(6):
        out = bank(spec)
        assert out.shape == spec.shape
    assert len(bank._memory) <= 4


def test_log_mixup_exp_bounds():
    a = torch.zeros(3)
    b = torch.zeros(3)
    out = log_mixup_exp(a, b, 0.5)
    assert torch.allclose(out, torch.zeros(3), atol=1e-5)


def test_noise_and_gain(spectrogram):
    assert GaussianNoise(0.1)(spectrogram).shape == spectrogram.shape
    assert RandomGain(0.5)(spectrogram).shape == spectrogram.shape


def test_two_view_produces_pair(spectrogram):
    v1, v2 = TwoView()(spectrogram)
    assert v1.shape == spectrogram.shape
    assert v2.shape == spectrogram.shape
