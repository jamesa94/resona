"""resona - a self-supervised audio representation learning toolkit."""

from __future__ import annotations

from ._version import __version__
from .frontend.mel import LogMelSpectrogram
from .models.mae import MaskedSpectrogramModel
from .nn.transformer import AudioTransformer

__all__ = [
    "__version__",
    "LogMelSpectrogram",
    "AudioTransformer",
    "MaskedSpectrogramModel",
]
