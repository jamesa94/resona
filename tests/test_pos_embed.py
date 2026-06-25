from __future__ import annotations

import pytest
import torch

from resona.nn.pos_embed import build_2d_sincos_pos_embed


def test_pos_embed_shape():
    pos = build_2d_sincos_pos_embed(192, (4, 6))
    assert pos.shape == (24, 192)


def test_pos_embed_bounded():
    pos = build_2d_sincos_pos_embed(64, (8, 8))
    assert torch.all(pos <= 1.0001)
    assert torch.all(pos >= -1.0001)


def test_pos_embed_requires_even_dim():
    with pytest.raises(ValueError):
        build_2d_sincos_pos_embed(63, (4, 4))
