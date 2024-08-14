from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from resona.data.collate import waveform_collate
from resona.data.synthetic import SyntheticTones
from resona.frontend.mel import LogMelSpectrogram
from resona.models.byol import BYOLModel
from resona.models.contrastive import ContrastiveModel
from resona.models.mae import MaskedSpectrogramModel
from resona.nn.transformer import AudioTransformer
from resona.train.trainer import Trainer


def _loader():
    ds = SyntheticTones(num_items=8, duration=0.96)
    return DataLoader(ds, batch_size=4, collate_fn=waveform_collate)


def _frontend():
    return LogMelSpectrogram(n_mels=64, hop_length=160)


def test_trainer_mae_decreases_or_runs():
    model = MaskedSpectrogramModel(
        spec_shape=(64, 96),
        embed_dim=48,
        depth=1,
        num_heads=2,
        decoder_dim=32,
        decoder_depth=1,
        decoder_heads=2,
    )
    trainer = Trainer(model, mode="mae", frontend=_frontend(), warmup_steps=1, total_steps=4)
    state = trainer.fit(_loader(), epochs=1)
    assert state.step == 2
    assert len(state.history) == 2


def test_trainer_contrastive_runs():
    enc = AudioTransformer(spec_shape=(64, 96), embed_dim=48, depth=1, num_heads=2)
    model = ContrastiveModel(enc, proj_dim=16)
    trainer = Trainer(
        model, mode="contrastive", frontend=_frontend(), warmup_steps=1, total_steps=4
    )
    state = trainer.fit(_loader(), epochs=1)
    assert state.step == 2


def test_trainer_byol_updates_target():
    enc = AudioTransformer(spec_shape=(64, 96), embed_dim=48, depth=1, num_heads=2)
    model = BYOLModel(enc, proj_dim=32, momentum=0.9)
    before = next(model.target_encoder.parameters()).clone()
    trainer = Trainer(model, mode="byol", frontend=_frontend(), warmup_steps=1, total_steps=4)
    trainer.fit(_loader(), epochs=1)
    after = next(model.target_encoder.parameters())
    assert not torch.equal(before, after)


def test_trainer_rejects_bad_mode():
    model = MaskedSpectrogramModel(spec_shape=(64, 96), embed_dim=48, depth=1, num_heads=2)
    try:
        Trainer(model, mode="bogus")
    except ValueError:
        return
    raise AssertionError("expected ValueError")
