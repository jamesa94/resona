"""Loss functions for the self-supervised objectives."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def masked_reconstruction_loss(
    pred: Tensor,
    target: Tensor,
    mask: Tensor,
    *,
    norm_pix: bool = True,
) -> Tensor:
    """Mean-squared error computed only over masked patches.

    Args:
        pred: Predicted patches ``(B, N, patch_dim)``.
        target: Ground-truth patches ``(B, N, patch_dim)``.
        mask: Binary mask ``(B, N)`` with ``1`` marking masked patches.
        norm_pix: Normalise each target patch to zero mean / unit variance
            before computing the loss (the MAE ``norm_pix_loss`` trick).
    """
    if norm_pix:
        mean = target.mean(dim=-1, keepdim=True)
        var = target.var(dim=-1, keepdim=True, unbiased=False)
        target = (target - mean) / torch.sqrt(var + 1e-6)

    loss = (pred - target).pow(2).mean(dim=-1)  # (B, N)
    denom = mask.sum().clamp(min=1.0)
    return (loss * mask).sum() / denom


def nt_xent_loss(z1: Tensor, z2: Tensor, *, temperature: float = 0.2) -> Tensor:
    """Normalised temperature-scaled cross entropy (SimCLR / InfoNCE).

    ``z1`` and ``z2`` are two views of the same ``B`` items. The positive for
    each embedding is its counterpart in the other view; everything else in the
    ``2B`` batch is a negative.
    """
    b = z1.shape[0]
    z = F.normalize(torch.cat([z1, z2], dim=0), dim=1)
    sim = z @ z.t() / temperature

    # Mask out self-similarity.
    self_mask = torch.eye(2 * b, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(self_mask, float("-inf"))

    targets = torch.cat(
        [torch.arange(b, 2 * b, device=z.device), torch.arange(0, b, device=z.device)]
    )
    return F.cross_entropy(sim, targets)


def byol_loss(online_pred: Tensor, target_proj: Tensor) -> Tensor:
    """Negative cosine similarity used by BYOL (symmetric variant)."""
    online = F.normalize(online_pred, dim=-1)
    target = F.normalize(target_proj, dim=-1)
    return (2.0 - 2.0 * (online * target).sum(dim=-1)).mean()
