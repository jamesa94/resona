"""Neural network building blocks (patching, encoder, heads)."""

from __future__ import annotations

from .attention import EncoderBlock, Mlp, trunc_normal_
from .heads import PredictionHead, ProjectionHead
from .patch import SpecPatchEmbed, grid_shape, patchify, unpatchify
from .pos_embed import build_2d_sincos_pos_embed
from .shape import match_spec_shape
from .transformer import AudioTransformer

__all__ = [
    "AudioTransformer",
    "EncoderBlock",
    "Mlp",
    "PredictionHead",
    "ProjectionHead",
    "SpecPatchEmbed",
    "build_2d_sincos_pos_embed",
    "grid_shape",
    "match_spec_shape",
    "patchify",
    "trunc_normal_",
    "unpatchify",
]
