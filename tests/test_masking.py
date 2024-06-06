from __future__ import annotations

import pytest
import torch

from resona.masking import random_masking, restore_tokens, structured_masking


def test_random_masking_keep_count():
    x = torch.randn(4, 24, 8)
    result = random_masking(x, 0.75)
    assert result.kept.shape == (4, 6, 8)
    assert result.mask.shape == (4, 24)
    # 75% of 24 == 18 masked tokens.
    assert int(result.mask.sum().item()) == 4 * 18


def test_random_masking_restore_is_inverse():
    x = torch.randn(2, 12, 5)
    result = random_masking(x, 0.5)
    mask_token = torch.zeros(1, 1, 5)
    restored = restore_tokens(result.kept, mask_token, result.ids_restore)
    assert restored.shape == x.shape
    # Visible tokens must survive the round-trip unchanged.
    keep = (result.mask == 0).unsqueeze(-1)
    assert torch.allclose(restored * keep, x * keep, atol=1e-5)


def test_random_masking_rejects_bad_ratio():
    with pytest.raises(ValueError):
        random_masking(torch.randn(1, 4, 2), 1.0)


def test_random_masking_is_reproducible():
    x = torch.randn(2, 16, 4)
    g1 = torch.Generator().manual_seed(0)
    g2 = torch.Generator().manual_seed(0)
    r1 = random_masking(x, 0.5, generator=g1)
    r2 = random_masking(x, 0.5, generator=g2)
    assert torch.equal(r1.mask, r2.mask)


def test_structured_masking_shapes():
    x = torch.randn(3, 24, 8)
    result = structured_masking(x, (4, 6), time_ratio=0.5, freq_ratio=0.25)
    assert result.mask.shape == (3, 24)
    assert result.kept.shape[0] == 3
    assert result.kept.shape[2] == 8
