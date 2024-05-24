"""Spectrogram transformer encoder.

:class:`AudioTransformer` ties the building blocks together: patch embedding,
fixed 2-D positional embeddings, an optional class token and a stack of
:class:`~resona.nn.attention.EncoderBlock` layers. It is deliberately small by
default so the toolkit trains on a laptop CPU for smoke tests while remaining the
same architecture you would scale up on a GPU.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .attention import EncoderBlock, trunc_normal_
from .patch import SpecPatchEmbed
from .pos_embed import build_2d_sincos_pos_embed


class AudioTransformer(nn.Module):
    """ViT-style encoder over spectrogram patches."""

    pos_embed: Tensor

    def __init__(
        self,
        *,
        spec_shape: tuple[int, int] = (64, 96),
        patch_size: tuple[int, int] = (16, 16),
        in_chans: int = 1,
        embed_dim: int = 192,
        depth: int = 6,
        num_heads: int = 3,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        use_cls_token: bool = True,
    ) -> None:
        super().__init__()
        self.spec_shape = spec_shape
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.use_cls_token = use_cls_token

        self.patch_embed = SpecPatchEmbed(
            patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim
        )
        gf = spec_shape[0] // patch_size[0]
        gt = spec_shape[1] // patch_size[1]
        self.grid = (gf, gt)
        self.num_patches = gf * gt

        pos = build_2d_sincos_pos_embed(embed_dim, self.grid)
        if use_cls_token:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
            trunc_normal_(self.cls_token)
            pos = torch.cat([torch.zeros(1, embed_dim), pos], dim=0)
        self.register_buffer("pos_embed", pos.unsqueeze(0), persistent=False)

        self.blocks = nn.ModuleList(
            EncoderBlock(embed_dim, num_heads, mlp_ratio=mlp_ratio, dropout=dropout)
            for _ in range(depth)
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, spec: Tensor) -> Tensor:
        """Encode a spectrogram batch into per-token features.

        Returns a tensor shaped ``(B, num_tokens, embed_dim)`` where the first
        token is the class token when enabled.
        """
        x = self.patch_embed(spec)
        if self.use_cls_token:
            cls = self.cls_token.expand(x.shape[0], -1, -1)
            x = torch.cat([cls, x], dim=1)
        x = x + self.pos_embed
        for block in self.blocks:
            x = block(x)
        return self.norm(x)

    def forward_tokens(self, tokens: Tensor) -> Tensor:
        """Run the block stack over an arbitrary token sequence (no patching)."""
        for block in self.blocks:
            tokens = block(tokens)
        return self.norm(tokens)
