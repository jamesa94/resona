from __future__ import annotations

import torch

from resona.nn.transformer import AudioTransformer


def test_encoder_with_cls_token(spectrogram):
    enc = AudioTransformer(spec_shape=(64, 96), embed_dim=96, depth=2, num_heads=3)
    out = enc(spectrogram)
    # 24 patches + 1 class token.
    assert out.shape == (2, 25, 96)


def test_encoder_without_cls_token(spectrogram):
    enc = AudioTransformer(
        spec_shape=(64, 96), embed_dim=96, depth=2, num_heads=3, use_cls_token=False
    )
    out = enc(spectrogram)
    assert out.shape == (2, 24, 96)


def test_encoder_is_differentiable(spectrogram):
    enc = AudioTransformer(spec_shape=(64, 96), embed_dim=48, depth=1, num_heads=2)
    out = enc(spectrogram)
    out.sum().backward()
    grads = [p.grad is not None for p in enc.parameters() if p.requires_grad]
    assert all(grads)


def test_forward_tokens():
    enc = AudioTransformer(spec_shape=(64, 96), embed_dim=48, depth=2, num_heads=2)
    tokens = torch.randn(2, 10, 48)
    out = enc.forward_tokens(tokens)
    assert out.shape == tokens.shape
