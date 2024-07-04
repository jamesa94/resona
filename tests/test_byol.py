from __future__ import annotations

import copy

import torch

from resona.models.byol import BYOLModel
from resona.nn.transformer import AudioTransformer


def _model():
    enc = AudioTransformer(spec_shape=(64, 96), embed_dim=96, depth=2, num_heads=3)
    return BYOLModel(enc, proj_dim=64, momentum=0.9)


def test_byol_loss_and_backward(spectrogram):
    model = _model()
    v2 = spectrogram + 0.01 * torch.randn_like(spectrogram)
    loss = model(spectrogram, v2)
    assert loss.item() >= 0
    loss.backward()
    assert model.predictor.net[0].weight.grad is not None


def test_target_network_is_frozen():
    model = _model()
    assert all(not p.requires_grad for p in model.target_encoder.parameters())


def test_ema_update_moves_target():
    model = _model()
    before = copy.deepcopy(dict(model.target_encoder.named_parameters()))
    # Perturb the online network, then run an EMA step.
    with torch.no_grad():
        for p in model.online_encoder.parameters():
            p.add_(1.0)
    model.update_target(0.5)
    changed = any(
        not torch.equal(before[name], p) for name, p in model.target_encoder.named_parameters()
    )
    assert changed
