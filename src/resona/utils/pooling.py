"""Token pooling helpers for turning sequences into clip embeddings."""

from __future__ import annotations

import torch
from torch import Tensor


def mean_pool(tokens: Tensor) -> Tensor:
    """Average over the token axis ``(B, N, D) -> (B, D)``."""
    return tokens.mean(dim=1)


def max_pool(tokens: Tensor) -> Tensor:
    """Max over the token axis ``(B, N, D) -> (B, D)``."""
    return tokens.max(dim=1).values


def mean_max_pool(tokens: Tensor) -> Tensor:
    """Concatenate mean and max pooling ``(B, N, D) -> (B, 2D)``.

    Combining the two captures both the average texture and the most salient
    event in a clip, which is a strong default for frozen-feature evaluation.
    """
    return torch.cat([mean_pool(tokens), max_pool(tokens)], dim=-1)
