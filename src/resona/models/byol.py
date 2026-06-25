"""BYOL-style non-contrastive pretraining with an EMA target network.

The online branch (encoder -> projector -> predictor) is trained to predict the
output of a momentum-updated target branch (encoder -> projector). Because there
are no negatives, the EMA target and the asymmetric predictor are what prevent
representation collapse.
"""

from __future__ import annotations

import copy

import torch
from torch import Tensor, nn

from ..losses import byol_loss
from ..nn.heads import PredictionHead, ProjectionHead
from ..nn.transformer import AudioTransformer
from ..utils.pooling import mean_pool


def _clone_frozen(module: nn.Module) -> nn.Module:
    target = copy.deepcopy(module)
    for param in target.parameters():
        param.requires_grad_(False)
    return target


class BYOLModel(nn.Module):
    """Bootstrap-Your-Own-Latent adapted to spectrogram encoders."""

    def __init__(
        self,
        encoder: AudioTransformer,
        *,
        proj_hidden_dim: int = 512,
        proj_dim: int = 256,
        momentum: float = 0.99,
    ) -> None:
        super().__init__()
        self.online_encoder = encoder
        self.online_projector = ProjectionHead(
            encoder.embed_dim, hidden_dim=proj_hidden_dim, out_dim=proj_dim
        )
        self.predictor = PredictionHead(proj_dim, hidden_dim=proj_hidden_dim)

        self.target_encoder = _clone_frozen(self.online_encoder)
        self.target_projector = _clone_frozen(self.online_projector)
        self.momentum = momentum

    def _pool(self, encoder: nn.Module, spec: Tensor) -> Tensor:
        tokens = encoder(spec)
        if self.online_encoder.use_cls_token:
            return tokens[:, 0]
        return mean_pool(tokens)

    def _online(self, spec: Tensor) -> Tensor:
        return self.predictor(self.online_projector(self._pool(self.online_encoder, spec)))

    @torch.no_grad()
    def _target(self, spec: Tensor) -> Tensor:
        return self.target_projector(self._pool(self.target_encoder, spec))

    @torch.no_grad()
    def update_target(self, momentum: float | None = None) -> None:
        """EMA update of the target network parameters and buffers."""
        m = self.momentum if momentum is None else momentum
        pairs = (
            (self.online_encoder, self.target_encoder),
            (self.online_projector, self.target_projector),
        )
        for online, target in pairs:
            for po, pt in zip(online.parameters(), target.parameters(), strict=False):
                pt.mul_(m).add_(po.detach(), alpha=1.0 - m)
            for bo, bt in zip(online.buffers(), target.buffers(), strict=False):
                bt.copy_(bo)

    def forward(self, view1: Tensor, view2: Tensor) -> Tensor:
        """Symmetric BYOL loss across the two views."""
        online_1, online_2 = self._online(view1), self._online(view2)
        target_1, target_2 = self._target(view1), self._target(view2)
        return 0.5 * (byol_loss(online_1, target_2) + byol_loss(online_2, target_1))
