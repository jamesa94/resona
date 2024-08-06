"""Spectrogram augmentations for self-supervised view generation."""

from __future__ import annotations

from .crop import RandomResizeCrop
from .mixup import MixupBank, log_mixup_exp
from .noise import GaussianNoise, RandomGain
from .spec_augment import FrequencyMask, SpecAugment, TimeMask
from .views import Compose, TwoView

__all__ = [
    "Compose",
    "FrequencyMask",
    "GaussianNoise",
    "MixupBank",
    "RandomGain",
    "RandomResizeCrop",
    "SpecAugment",
    "TimeMask",
    "TwoView",
    "log_mixup_exp",
]
