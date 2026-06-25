"""Mel filterbank construction.

This module builds the triangular mel filterbank used to project a linear
power/magnitude spectrogram onto the mel scale. The implementation follows the
Slaney convention by default (the same one librosa uses) and also supports the
HTK formula, so spectrograms produced here line up with the wider ecosystem.

Keeping this in pure PyTorch means the frontend has no dependency on
``torchaudio``/``librosa`` and stays differentiable end to end.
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


def mel_filterbank(
    *,
    n_mels: int,
    n_fft: int,
    sample_rate: int,
    f_min: float = 0.0,
    f_max: float | None = None,
    htk: bool = False,
    norm: str | None = "slaney",
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Create a ``(n_mels, n_fft // 2 + 1)`` mel filterbank matrix.

    Args:
        n_mels: Number of mel bands.
        n_fft: FFT size used for the underlying spectrogram.
        sample_rate: Audio sample rate in Hz.
        f_min: Lowest frequency edge of the filterbank.
        f_max: Highest frequency edge; defaults to the Nyquist frequency.
        htk: Use the HTK mel formula instead of the Slaney convention.
        norm: ``"slaney"`` applies area normalisation; ``None`` leaves the
            triangles at unit peak.

    Returns:
        A weight matrix that maps a linear spectrogram onto mel bands via
        ``mel_spec = fb @ spec``.
    """
    if f_max is None:
        f_max = sample_rate / 2.0
    if f_max > sample_rate / 2.0:
        raise ValueError(f"f_max={f_max} exceeds Nyquist {sample_rate / 2.0}")
    if n_mels <= 0:
        raise ValueError("n_mels must be positive")

    n_freqs = n_fft // 2 + 1
    fft_freqs = torch.linspace(0.0, sample_rate / 2.0, n_freqs, dtype=dtype)

    min_mel = hz_to_mel(f_min, htk=htk)
    max_mel = hz_to_mel(f_max, htk=htk)
    mel_points = torch.linspace(min_mel, max_mel, n_mels + 2, dtype=dtype)
    hz_points = mel_to_hz(mel_points, htk=htk)

    # Slope of each side of every triangle.
    diff = hz_points[1:] - hz_points[:-1]
    ramps = hz_points.unsqueeze(1) - fft_freqs.unsqueeze(0)  # (n_mels+2, n_freqs)

    lower = -ramps[:-2] / diff[:-1].unsqueeze(1)
    upper = ramps[2:] / diff[1:].unsqueeze(1)
    fb = torch.clamp(torch.minimum(lower, upper), min=0.0)

    if norm == "slaney":
        enorm = 2.0 / (hz_points[2 : n_mels + 2] - hz_points[:n_mels])
        fb *= enorm.unsqueeze(1)
    elif norm is not None:
        raise ValueError(f"Unknown norm: {norm!r}")

    return fb.to(dtype)
