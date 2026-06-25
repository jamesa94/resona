"""Mel scale conversions.

Helpers to move between Hz and the mel scale, following the Slaney convention by
default (the same one librosa uses) with an optional HTK formula. The filterbank
that uses these lives alongside in this module.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

# Slaney-style mel scale break point.
_F_SP = 200.0 / 3.0
_MIN_LOG_HZ = 1000.0
_MIN_LOG_MEL = _MIN_LOG_HZ / _F_SP
_LOGSTEP = math.log(6.4) / 27.0


def hz_to_mel(freq: float, *, htk: bool = False) -> float:
    """Convert a frequency in Hz to the mel scale."""
    if htk:
        return 2595.0 * math.log10(1.0 + freq / 700.0)

    mel = freq / _F_SP
    if freq >= _MIN_LOG_HZ:
        mel = _MIN_LOG_MEL + math.log(freq / _MIN_LOG_HZ) / _LOGSTEP
    return mel


def mel_to_hz(mel: Tensor, *, htk: bool = False) -> Tensor:
    """Convert mel-scale values back to Hz (vectorised over a tensor)."""
    if htk:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    freq = _F_SP * mel
    log_region = mel >= _MIN_LOG_MEL
    freq = torch.where(
        log_region,
        _MIN_LOG_HZ * torch.exp(_LOGSTEP * (mel - _MIN_LOG_MEL)),
        freq,
    )
    return freq
