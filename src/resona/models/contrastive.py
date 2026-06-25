"""Contrastive (SimCLR-style) spectrogram pretraining.

Two augmented views of the same clip are encoded, pooled into clip embeddings,
projected, and pulled together with the NT-Xent loss while being pushed away
from every other clip in the batch.
"""

from __future__ import annotations

from torch import Tensor, nn

from ..losses import nt_xent_loss
from ..nn.heads import ProjectionHead
from ..nn.transformer import AudioTransformer
from ..utils.pooling import mean_pool


class ContrastiveModel(nn.Module):
    """Encoder + projection head trained with InfoNCE/NT-Xent."""

    def __init__(
        self,
        encoder: AudioTransformer,
        *,
        proj_hidden_dim: int = 512,
        proj_dim: int = 128,
        temperature: float = 0.2,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.temperature = temperature
        self.projector = ProjectionHead(
            encoder.embed_dim, hidden_dim=proj_hidden_dim, out_dim=proj_dim
        )

    def embed(self, spec: Tensor) -> Tensor:
        """Pooled encoder embedding for a spectrogram batch ``(B, D)``."""
        tokens = self.encoder(spec)
        if self.encoder.use_cls_token:
            return tokens[:, 0]
        return mean_pool(tokens)

    def project(self, spec: Tensor) -> Tensor:
        return self.projector(self.embed(spec))

    def forward(self, view1: Tensor, view2: Tensor) -> Tensor:
        """Return the NT-Xent loss for a pair of augmented views."""
        z1 = self.project(view1)
        z2 = self.project(view2)
        return nt_xent_loss(z1, z2, temperature=self.temperature)
