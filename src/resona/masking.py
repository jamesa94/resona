"""Token masking strategies for masked-spectrogram modelling.

The workhorse is :func:`random_masking`, which implements the per-sample
shuffle/restore trick popularised by MAE: draw uniform noise, ``argsort`` it to
get a random permutation, keep the first ``1 - mask_ratio`` tokens and remember
``ids_restore`` so the decoder can scatter mask tokens back into place. The
structured variant masks whole frequency/time strips instead, which tends to
produce harder, more acoustically meaningful reconstruction targets.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor


class MaskResult(NamedTuple):
    """Bundle returned by the masking functions."""

    kept: Tensor  # (B, len_keep, D) visible tokens
    mask: Tensor  # (B, N) binary mask, 1 == removed
    ids_restore: Tensor  # (B, N) inverse permutation


def random_masking(
    x: Tensor, mask_ratio: float, *, generator: torch.Generator | None = None
) -> MaskResult:
    """Randomly keep ``1 - mask_ratio`` of the tokens in each sample.

    Args:
        x: Token sequence shaped ``(B, N, D)``.
        mask_ratio: Fraction of tokens to remove, in ``[0, 1)``.

    Returns:
        A :class:`MaskResult` with the visible tokens, the binary mask (``1`` for
        removed tokens) and the restore indices used to undo the shuffle.
    """
    if not 0.0 <= mask_ratio < 1.0:
        raise ValueError("mask_ratio must be in [0, 1)")
    b, n, _ = x.shape
    len_keep = max(1, round(n * (1.0 - mask_ratio)))

    noise = torch.rand(b, n, device=x.device, generator=generator)
    ids_shuffle = torch.argsort(noise, dim=1)
    ids_restore = torch.argsort(ids_shuffle, dim=1)

    ids_keep = ids_shuffle[:, :len_keep]
    kept = torch.gather(x, 1, ids_keep.unsqueeze(-1).expand(-1, -1, x.shape[2]))

    mask = torch.ones(b, n, device=x.device)
    mask[:, :len_keep] = 0
    mask = torch.gather(mask, 1, ids_restore)
    return MaskResult(kept, mask, ids_restore)


def restore_tokens(kept: Tensor, mask_token: Tensor, ids_restore: Tensor) -> Tensor:
    """Re-insert ``mask_token`` for the removed positions and undo the shuffle.

    Args:
        kept: Visible tokens (typically the encoder output) ``(B, len_keep, D)``.
        mask_token: Learnable token ``(1, 1, D)`` broadcast over masked slots.
        ids_restore: Restore indices from :func:`random_masking`.

    Returns:
        Full token sequence ``(B, N, D)`` in the original order.
    """
    b, n = ids_restore.shape
    len_keep = kept.shape[1]
    pad = mask_token.expand(b, n - len_keep, -1)
    x = torch.cat([kept, pad], dim=1)
    return torch.gather(x, 1, ids_restore.unsqueeze(-1).expand(-1, -1, kept.shape[2]))


def structured_masking(
    x: Tensor,
    grid: tuple[int, int],
    *,
    time_ratio: float = 0.0,
    freq_ratio: float = 0.0,
    generator: torch.Generator | None = None,
) -> MaskResult:
    """Mask whole time columns and/or frequency rows of the patch grid.

    The two ratios are applied independently and combined, mirroring the 2-D
    masking used in AudioMAE. Tokens are assumed to be in freq-major order.
    """
    gf, gt = grid
    b, n, _ = x.shape
    if n != gf * gt:
        raise ValueError(f"token count {n} does not match grid {grid}")

    keep_grid = torch.ones(b, gf, gt, device=x.device)
    if freq_ratio > 0.0:
        n_mask = round(gf * freq_ratio)
        idx = torch.argsort(torch.rand(b, gf, device=x.device, generator=generator), dim=1)
        for i in range(b):
            keep_grid[i, idx[i, :n_mask], :] = 0
    if time_ratio > 0.0:
        n_mask = round(gt * time_ratio)
        idx = torch.argsort(torch.rand(b, gt, device=x.device, generator=generator), dim=1)
        for i in range(b):
            keep_grid[i, :, idx[i, :n_mask]] = 0

    keep_flat = keep_grid.reshape(b, n)
    mask = 1.0 - keep_flat

    # Sort so kept tokens come first; gather them into a ragged-free tensor by
    # using the minimum kept count across the batch (keeps shapes static).
    order = torch.argsort(mask, dim=1, stable=True)
    ids_restore = torch.argsort(order, dim=1)
    len_keep = int(keep_flat.sum(dim=1).min().item())
    ids_keep = order[:, :len_keep]
    kept = torch.gather(x, 1, ids_keep.unsqueeze(-1).expand(-1, -1, x.shape[2]))
    return MaskResult(kept, mask, ids_restore)
