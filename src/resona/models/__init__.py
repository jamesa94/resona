"""Self-supervised models: masked reconstruction and joint-embedding."""

from __future__ import annotations

from .byol import BYOLModel
from .contrastive import ContrastiveModel
from .mae import MaeOutput, MaskedSpectrogramModel

__all__ = [
    "BYOLModel",
    "ContrastiveModel",
    "MaeOutput",
    "MaskedSpectrogramModel",
]
