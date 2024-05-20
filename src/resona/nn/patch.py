"""Spectrogram patch embedding and (un)patchify utilities.

A spectrogram of shape ``(B, 1, F, T)`` is split into a grid of non-overlapping
``patch_f x patch_t`` patches. ``patchify`` flattens those patches into a token
sequence (used by the reconstruction loss), while :class:`SpecPatchEmbed`
projects each patch to the model dimension with a strided convolution.
"""

from __future__ import annotations

from torch import Tensor, nn


def grid_shape(spec_shape: tuple[int, int], patch_size: tuple[int, int]) -> tuple[int, int]:
    """Return the ``(freq_patches, time_patches)`` grid for a spectrogram."""
    f, t = spec_shape
    pf, pt = patch_size
    if f % pf != 0 or t % pt != 0:
        raise ValueError(f"spectrogram {spec_shape} not divisible by patch size {patch_size}")
    return f // pf, t // pt


def patchify(spec: Tensor, patch_size: tuple[int, int]) -> Tensor:
    """Flatten a spectrogram into patch tokens.

    Args:
        spec: Tensor shaped ``(B, 1, F, T)``.
        patch_size: ``(patch_f, patch_t)``.

    Returns:
        Tensor shaped ``(B, n_patches, patch_f * patch_t)`` in row-major
        (freq-then-time) patch order.
    """
    if spec.dim() != 4 or spec.shape[1] != 1:
        raise ValueError(f"expected (B, 1, F, T), got {tuple(spec.shape)}")
    b, _, f, t = spec.shape
    pf, pt = patch_size
    gf, gt = grid_shape((f, t), patch_size)

    x = spec.reshape(b, gf, pf, gt, pt)
    x = x.permute(0, 1, 3, 2, 4).contiguous()
    return x.reshape(b, gf * gt, pf * pt)


def unpatchify(patches: Tensor, patch_size: tuple[int, int], grid: tuple[int, int]) -> Tensor:
    """Inverse of :func:`patchify`; rebuild ``(B, 1, F, T)`` from tokens."""
    b, n, _ = patches.shape
    gf, gt = grid
    pf, pt = patch_size
    if n != gf * gt:
        raise ValueError(f"token count {n} does not match grid {grid}")

    x = patches.reshape(b, gf, gt, pf, pt)
    x = x.permute(0, 1, 3, 2, 4).contiguous()
    return x.reshape(b, 1, gf * pf, gt * pt)


class SpecPatchEmbed(nn.Module):
    """Project spectrogram patches to ``embed_dim`` with a strided conv."""

    def __init__(
        self,
        *,
        patch_size: tuple[int, int] = (16, 16),
        in_chans: int = 1,
        embed_dim: int = 192,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, spec: Tensor) -> Tensor:
        """Return patch tokens shaped ``(B, n_patches, embed_dim)``."""
        x = self.proj(spec)  # (B, C, gf, gt)
        return x.flatten(2).transpose(1, 2)
