from __future__ import annotations

import torch

from resona.models.contrastive import ContrastiveModel
from resona.nn.transformer import AudioTransformer


def _model():
    enc = AudioTransformer(spec_shape=(64, 96), embed_dim=96, depth=2, num_heads=3)
    return ContrastiveModel(enc, proj_dim=32, temperature=0.2)


def test_contrastive_loss_positive(spectrogram):
    model = _model()
    loss = model(spectrogram, spectrogram + 0.01 * torch.randn_like(spectrogram))
    assert loss.item() > 0


def test_contrastive_embed_shape(spectrogram):
    model = _model()
    emb = model.embed(spectrogram)
    assert emb.shape == (2, 96)


def test_contrastive_backward(spectrogram):
    model = _model()
    v2 = spectrogram + 0.01 * torch.randn_like(spectrogram)
    loss = model(spectrogram, v2)
    loss.backward()
    assert model.projector.net[0].weight.grad is not None
