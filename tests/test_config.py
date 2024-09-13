from __future__ import annotations

import pytest

from resona.config import TrainConfig


def test_default_config():
    cfg = TrainConfig()
    assert cfg.mode == "mae"
    assert cfg.frontend.n_mels == 64
    assert cfg.model.patch_size == (16, 16)


def test_from_dict_nested():
    cfg = TrainConfig.from_dict(
        {"mode": "byol", "frontend": {"n_mels": 80}, "model": {"embed_dim": 256}}
    )
    assert cfg.mode == "byol"
    assert cfg.frontend.n_mels == 80
    assert cfg.model.embed_dim == 256


def test_from_dict_tuple_coercion():
    cfg = TrainConfig.from_dict({"model": {"spec_shape": [128, 192]}})
    assert cfg.model.spec_shape == (128, 192)


def test_from_dict_rejects_unknown_key():
    with pytest.raises(ValueError):
        TrainConfig.from_dict({"frontend": {"bogus": 1}})


def test_roundtrip_to_dict():
    cfg = TrainConfig(mode="contrastive")
    data = cfg.to_dict()
    assert data["mode"] == "contrastive"
    assert data["optim"]["epochs"] == 5
