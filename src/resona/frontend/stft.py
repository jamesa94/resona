"""Short-time Fourier transform helpers built on ``torch.stft``.

The thin wrappers here keep window handling and power conversion in one place so
the :class:`~resona.frontend.mel.LogMelSpectrogram` module stays readable.
"""

from __future__ import annotations

import torch
from torch import Tensor

_WINDOWS = {
    "hann": torch.hann_window,
    "hamming": torch.hamming_window,
    "blackman": torch.blackman_window,
}


def get_window(name: str, win_length: int, *, dtype: torch.dtype = torch.float32) -> Tensor:
    """Return a window tensor by name (``hann``, ``hamming`` or ``blackman``)."""
    try:
        fn = _WINDOWS[name]
    except KeyError as exc:  # pragma: no cover - defensive branch
        raise ValueError(f"Unknown window {name!r}; choose from {sorted(_WINDOWS)}") from exc
    return fn(win_length, periodic=True, dtype=dtype)


def spectrogram(
    waveform: Tensor,
    *,
    n_fft: int,
    hop_length: int,
    win_length: int,
    window: Tensor,
    center: bool = True,
    power: float | None = 2.0,
    pad_mode: str = "reflect",
) -> Tensor:
    """Compute a (power) spectrogram from a waveform.

    Args:
        waveform: Tensor shaped ``(..., time)``.
        power: Exponent applied to the magnitude. ``None`` returns the complex
            spectrogram, ``1.0`` the magnitude and ``2.0`` the power spectrogram.

    Returns:
        Tensor shaped ``(..., n_fft // 2 + 1, frames)``.
    """
    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)
        squeeze = True
    else:
        squeeze = False

    leading = waveform.shape[:-1]
    flat = waveform.reshape(-1, waveform.shape[-1])

    spec = torch.stft(
        flat,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window.to(flat.dtype),
        center=center,
        pad_mode=pad_mode,
        normalized=False,
        onesided=True,
        return_complex=True,
    )

    if power is None:
        out = spec
    else:
        mag = spec.abs()
        out = mag if power == 1.0 else mag.pow(power)

    out = out.reshape(*leading, out.shape[-2], out.shape[-1])
    if squeeze:
        out = out.squeeze(0)
    return out
