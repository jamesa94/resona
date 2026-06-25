"""Masked-spectrogram autoencoder.

A log-mel spectrogram is split into patches; a random subset is dropped; the
encoder sees only the visible patches; a lightweight decoder fills in learnable
mask tokens and reconstructs the missing patches. Training minimises the MSE on
the masked patches only. After pretraining the decoder is discarded and the
encoder produces the representations.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor, nn

from ..losses import masked_reconstruction_loss
from ..masking import random_masking, restore_tokens
from ..nn.attention import EncoderBlock, trunc_normal_
from ..nn.patch import SpecPatchEmbed, patchify
from ..nn.pos_embed import build_2d_sincos_pos_embed


class MaeOutput(NamedTuple):
    """Container for a forward/loss pass of the MAE model."""

    loss: Tensor
    pred: Tensor
    mask: Tensor


class MaskedSpectrogramModel(nn.Module):
    """MAE-style masked spectrogram autoencoder.

    Args:
        spec_shape: ``(n_mels, frames)`` of the input spectrogram.
        patch_size: Patch grid size in ``(freq, time)``.
        embed_dim/depth/num_heads: Encoder configuration.
        decoder_dim/decoder_depth/decoder_heads: Decoder configuration; the
            decoder is intentionally narrower than the encoder.
        mask_ratio: Fraction of patches hidden from the encoder.
        norm_pix_loss: Normalise each target patch before the loss.
    """

    enc_pos_embed: Tensor
    dec_pos_embed: Tensor

    def __init__(
        self,
        *,
        spec_shape: tuple[int, int] = (64, 96),
        patch_size: tuple[int, int] = (16, 16),
        in_chans: int = 1,
        embed_dim: int = 192,
        depth: int = 6,
        num_heads: int = 3,
        decoder_dim: int = 128,
        decoder_depth: int = 2,
        decoder_heads: int = 4,
        mlp_ratio: float = 4.0,
        mask_ratio: float = 0.75,
        norm_pix_loss: bool = True,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.mask_ratio = mask_ratio
        self.norm_pix_loss = norm_pix_loss
        gf = spec_shape[0] // patch_size[0]
        gt = spec_shape[1] // patch_size[1]
        self.grid = (gf, gt)
        self.num_patches = gf * gt
        patch_dim = patch_size[0] * patch_size[1] * in_chans

        # --- encoder ---
        self.patch_embed = SpecPatchEmbed(
            patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim
        )
        enc_pos = build_2d_sincos_pos_embed(embed_dim, self.grid).unsqueeze(0)
        self.register_buffer("enc_pos_embed", enc_pos, persistent=False)
        self.encoder = nn.ModuleList(
            EncoderBlock(embed_dim, num_heads, mlp_ratio=mlp_ratio) for _ in range(depth)
        )
        self.enc_norm = nn.LayerNorm(embed_dim)

        # --- decoder ---
        self.decoder_embed = nn.Linear(embed_dim, decoder_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_dim))
        dec_pos = build_2d_sincos_pos_embed(decoder_dim, self.grid).unsqueeze(0)
        self.register_buffer("dec_pos_embed", dec_pos, persistent=False)
        self.decoder = nn.ModuleList(
            EncoderBlock(decoder_dim, decoder_heads, mlp_ratio=mlp_ratio)
            for _ in range(decoder_depth)
        )
        self.dec_norm = nn.LayerNorm(decoder_dim)
        self.decoder_pred = nn.Linear(decoder_dim, patch_dim)

        trunc_normal_(self.mask_token)

    def forward_encoder(self, spec: Tensor, mask_ratio: float):
        x = self.patch_embed(spec) + self.enc_pos_embed
        kept, mask, ids_restore = random_masking(x, mask_ratio)
        for block in self.encoder:
            kept = block(kept)
        return self.enc_norm(kept), mask, ids_restore

    def forward_decoder(self, latent: Tensor, ids_restore: Tensor) -> Tensor:
        x = self.decoder_embed(latent)
        x = restore_tokens(x, self.mask_token, ids_restore)
        x = x + self.dec_pos_embed
        for block in self.decoder:
            x = block(x)
        x = self.dec_norm(x)
        return self.decoder_pred(x)

    def forward(self, spec: Tensor, mask_ratio: float | None = None) -> MaeOutput:
        """Reconstruct masked patches and return the loss."""
        ratio = self.mask_ratio if mask_ratio is None else mask_ratio
        latent, mask, ids_restore = self.forward_encoder(spec, ratio)
        pred = self.forward_decoder(latent, ids_restore)
        target = patchify(spec, self.patch_size)
        loss = masked_reconstruction_loss(pred, target, mask, norm_pix=self.norm_pix_loss)
        return MaeOutput(loss, pred, mask)

    @torch.no_grad()
    def encode(self, spec: Tensor) -> Tensor:
        """Encode without masking; returns token features ``(B, N, D)``."""
        x = self.patch_embed(spec) + self.enc_pos_embed
        for block in self.encoder:
            x = block(x)
        return self.enc_norm(x)
