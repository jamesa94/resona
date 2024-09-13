from __future__ import annotations

import pytest
import torch

from resona.embed import Embedder, load_pretrained
from resona.frontend.mel import LogMelSpectrogram
from resona.nn.transformer import AudioTransformer
from resona.train.checkpoint import save_checkpoint


def _encoder():
    return AudioTransformer(spec_shape=(64, 96), embed_dim=96, depth=2, num_heads=3)


def test_embedder_mean_max_dim():
    front = LogMelSpectrogram(n_mels=64)
    emb = Embedder(_encoder(), front, pooling="mean_max")
    out = emb(torch.randn(2, 15_200))
    assert out.shape == (2, 192)
    assert emb.output_dim == 192


def test_embedder_cls_pooling():
    front = LogMelSpectrogram(n_mels=64)
    emb = Embedder(_encoder(), front, pooling="cls")
    out = emb(torch.randn(2, 15_200))
    assert out.shape == (2, 96)


def test_embedder_rejects_bad_pooling():
    with pytest.raises(ValueError):
        Embedder(_encoder(), pooling="nonsense")


def test_load_pretrained_roundtrip(tmp_path):
    enc = _encoder()
    ckpt = tmp_path / "enc.pt"
    save_checkpoint(ckpt, enc)
    emb = load_pretrained(ckpt, _encoder(), LogMelSpectrogram(n_mels=64))
    out = emb(torch.randn(1, 15_200))
    assert out.shape[0] == 1
