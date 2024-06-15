from __future__ import annotations

import torch

from resona.losses import byol_loss, masked_reconstruction_loss, nt_xent_loss


def test_masked_loss_only_counts_masked():
    pred = torch.zeros(1, 4, 3)
    target = torch.ones(1, 4, 3)
    mask = torch.tensor([[1.0, 0.0, 1.0, 0.0]])
    loss = masked_reconstruction_loss(pred, target, mask, norm_pix=False)
    assert torch.isclose(loss, torch.tensor(1.0))


def test_masked_loss_zero_when_perfect():
    x = torch.randn(2, 6, 4)
    mask = torch.ones(2, 6)
    loss = masked_reconstruction_loss(x, x.clone(), mask, norm_pix=False)
    assert loss.item() < 1e-10


def test_nt_xent_lower_for_aligned_views():
    base = torch.randn(8, 16)
    aligned = nt_xent_loss(base, base.clone(), temperature=0.2)
    shuffled = nt_xent_loss(base, base[torch.randperm(8)], temperature=0.2)
    assert aligned < shuffled


def test_byol_loss_range():
    a = torch.randn(4, 10)
    loss = byol_loss(a, a.clone())
    assert loss.item() < 1e-5
    opposite = byol_loss(a, -a)
    assert opposite.item() > 3.0
