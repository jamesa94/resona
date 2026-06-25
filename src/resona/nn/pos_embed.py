"""Fixed 2-D sine-cosine positional embeddings for spectrogram grids.

Audio patches live on a 2-D (frequency, time) grid, so a 2-D sin-cos embedding
encodes both axes. Half of the channels describe the frequency position and half
the time position. The embeddings are deterministic, which keeps pretraining and
inference perfectly aligned without learning extra parameters.
"""

from __future__ import annotations

import torch
from torch import Tensor


def _sincos_1d(dim: int, positions: Tensor) -> Tensor:
    """1-D sin-cos embedding for a vector of positions."""
    if dim % 2 != 0:
        raise ValueError("embedding dim per axis must be even")
    omega = torch.arange(dim // 2, dtype=torch.float32) / (dim / 2.0)
    omega = 1.0 / (10_000.0**omega)
    out = positions.float().unsqueeze(1) * omega.unsqueeze(0)
    return torch.cat([torch.sin(out), torch.cos(out)], dim=1)


def build_2d_sincos_pos_embed(embed_dim: int, grid: tuple[int, int]) -> Tensor:
    """Return positional embeddings shaped ``(grid_f * grid_t, embed_dim)``."""
    if embed_dim % 2 != 0:
        raise ValueError("embed_dim must be even for a 2-D embedding")
    gf, gt = grid
    grid_f = torch.arange(gf, dtype=torch.float32)
    grid_t = torch.arange(gt, dtype=torch.float32)
    mesh_t, mesh_f = torch.meshgrid(grid_t, grid_f, indexing="xy")

    half = embed_dim // 2
    emb_f = _sincos_1d(half, mesh_f.reshape(-1))
    emb_t = _sincos_1d(half, mesh_t.reshape(-1))
    return torch.cat([emb_f, emb_t], dim=1)
