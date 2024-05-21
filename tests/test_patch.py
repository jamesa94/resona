from __future__ import annotations

import pytest
import torch

from resona.nn.patch import SpecPatchEmbed, grid_shape, patchify, unpatchify


def test_grid_shape():
    assert grid_shape((64, 96), (16, 16)) == (4, 6)


def test_grid_shape_rejects_indivisible():
    with pytest.raises(ValueError):
        grid_shape((64, 100), (16, 16))


def test_patchify_roundtrip(spectrogram):
    patches = patchify(spectrogram, (16, 16))
    assert patches.shape == (2, 24, 256)
    restored = unpatchify(patches, (16, 16), (4, 6))
    assert torch.allclose(restored, spectrogram)


def test_patchify_rejects_bad_shape():
    with pytest.raises(ValueError):
        patchify(torch.randn(2, 3, 64, 96), (16, 16))


def test_patch_embed_shape(spectrogram):
    embed = SpecPatchEmbed(patch_size=(16, 16), embed_dim=192)
    tokens = embed(spectrogram)
    assert tokens.shape == (2, 24, 192)
