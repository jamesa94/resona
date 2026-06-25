"""Log-mel spectrogram frontend.

:class:`LogMelSpectrogram` is the single entry point most users touch: hand it a
waveform tensor and it returns a log-compressed mel spectrogram ready to be
patchified and fed to an encoder. The filterbank is registered as a buffer so it
moves with ``.to(device)`` and is saved alongside model weights.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .melscale import mel_filterbank
from .stft import get_window, spectrogram


class LogMelSpectrogram(nn.Module):
    """Convert raw waveforms to log-mel spectrograms.

    The defaults (16 kHz, 64 mels, 10 ms hop) match the configuration used by
    most self-supervised audio models and keep the time axis dense enough for
    patch-based encoders.
    """

    window: Tensor
    filterbank: Tensor

    def __init__(
        self,
        *,
        sample_rate: int = 16_000,
        n_fft: int = 1024,
        hop_length: int = 160,
        win_length: int | None = None,
        n_mels: int = 64,
        f_min: float = 0.0,
        f_max: float | None = None,
        window: str = "hann",
        power: float = 2.0,
        log_offset: float = 1e-6,
        htk: bool = False,
        norm: str | None = "slaney",
        center: bool = True,
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length or n_fft
        self.n_mels = n_mels
        self.power = power
        self.log_offset = log_offset
        self.center = center

        window_tensor = get_window(window, self.win_length)
        self.register_buffer("window", window_tensor, persistent=False)

        fb = mel_filterbank(
            n_mels=n_mels,
            n_fft=n_fft,
            sample_rate=sample_rate,
            f_min=f_min,
            f_max=f_max,
            htk=htk,
            norm=norm,
        )
        self.register_buffer("filterbank", fb, persistent=False)

    def forward(self, waveform: Tensor) -> Tensor:
        """Return log-mel spectrograms shaped ``(..., n_mels, frames)``."""
        spec = spectrogram(
            waveform,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            center=self.center,
            power=self.power,
        )
        mel = torch.matmul(self.filterbank.to(spec.dtype), spec)
        return torch.log(mel + self.log_offset)

    def extra_repr(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"sample_rate={self.sample_rate}, n_fft={self.n_fft}, "
            f"hop_length={self.hop_length}, n_mels={self.n_mels}"
        )
