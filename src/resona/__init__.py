"""resona - a self-supervised audio representation learning toolkit.

The package bundles a pure-PyTorch log-mel frontend, a spectrogram transformer
encoder, and three pretraining objectives:

* :class:`~resona.models.mae.MaskedSpectrogramModel` - masked spectrogram
  reconstruction (MAE).
* :class:`~resona.models.contrastive.ContrastiveModel` - SimCLR-style NT-Xent.
* :class:`~resona.models.byol.BYOLModel` - BYOL with an EMA target.

After pretraining, :class:`~resona.embed.Embedder` turns waveforms into
fixed-size clip embeddings.
"""

from __future__ import annotations

from ._version import __version__
from .augment import SpecAugment, TwoView
from .embed import Embedder, load_pretrained
from .frontend.mel import LogMelSpectrogram
from .models.byol import BYOLModel
from .models.contrastive import ContrastiveModel
from .models.mae import MaskedSpectrogramModel
from .nn.transformer import AudioTransformer
from .train.trainer import Trainer

__all__ = [
    "AudioTransformer",
    "BYOLModel",
    "ContrastiveModel",
    "Embedder",
    "LogMelSpectrogram",
    "MaskedSpectrogramModel",
    "SpecAugment",
    "Trainer",
    "TwoView",
    "__version__",
    "load_pretrained",
]
