"""High-level embedding API.

:class:`Embedder` wraps a trained encoder and the matching frontend so callers
can go straight from a waveform tensor to a fixed-size representation. This is
the interface most downstream users want after pretraining is done.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor, nn

from .frontend.mel import LogMelSpectrogram
from .nn.transformer import AudioTransformer
from .train.checkpoint import load_checkpoint
from .utils.pooling import mean_max_pool


class Embedder(nn.Module):
    """Turn waveforms into clip-level embeddings with a frozen encoder."""

    def __init__(
        self,
        encoder: AudioTransformer,
        frontend: LogMelSpectrogram | None = None,
        *,
        pooling: str = "mean_max",
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.frontend = frontend or LogMelSpectrogram(n_mels=encoder.spec_shape[0])
        if pooling not in {"mean_max", "mean", "cls"}:
            raise ValueError(f"unknown pooling {pooling!r}")
        self.pooling = pooling

    def _pool(self, tokens: Tensor) -> Tensor:
        if self.pooling == "cls" and self.encoder.use_cls_token:
            return tokens[:, 0]
        patches = tokens[:, 1:] if self.encoder.use_cls_token else tokens
        if self.pooling == "mean":
            return patches.mean(dim=1)
        return mean_max_pool(patches)

    @torch.no_grad()
    def forward(self, waveform: Tensor) -> Tensor:
        """Embed a batch of waveforms ``(B, T)`` -> ``(B, D)``."""
        self.eval()
        spec = self.frontend(waveform)
        if spec.dim() == 3:
            spec = spec.unsqueeze(1)
        # Crop/pad the time axis so the patch grid matches the encoder.
        target_t = self.encoder.spec_shape[1]
        if spec.shape[-1] > target_t:
            spec = spec[..., :target_t]
        elif spec.shape[-1] < target_t:
            spec = torch.nn.functional.pad(spec, (0, target_t - spec.shape[-1]))
        tokens = self.encoder(spec)
        return self._pool(tokens)

    @property
    def output_dim(self) -> int:
        factor = 2 if self.pooling == "mean_max" else 1
        return self.encoder.embed_dim * factor


def load_pretrained(
    checkpoint: str | Path,
    encoder: AudioTransformer,
    frontend: LogMelSpectrogram | None = None,
    *,
    pooling: str = "mean_max",
) -> Embedder:
    """Build an :class:`Embedder` and load encoder weights from a checkpoint."""
    load_checkpoint(checkpoint, encoder, strict=False)
    return Embedder(encoder, frontend, pooling=pooling)
