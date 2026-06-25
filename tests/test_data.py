from __future__ import annotations

import numpy as np
import pytest
import torch

from resona.data.collate import fix_length, waveform_collate
from resona.data.precompute import PrecomputedMelDataset, precompute_folder
from resona.data.synthetic import SyntheticTones
from resona.frontend.mel import LogMelSpectrogram


def test_synthetic_dataset_deterministic():
    ds1 = SyntheticTones(num_items=4, seed=7)
    ds2 = SyntheticTones(num_items=4, seed=7)
    assert torch.equal(ds1[0], ds2[0])
    assert ds1[0].shape == (ds1.num_samples,)


def test_synthetic_index_bounds():
    ds = SyntheticTones(num_items=2)
    with pytest.raises(IndexError):
        _ = ds[5]


def test_fix_length_crop_and_pad():
    wave = torch.arange(10).float()
    assert fix_length(wave, 4).shape == (4,)
    assert fix_length(wave, 16).shape == (16,)


def test_waveform_collate_stacks():
    batch = [torch.randn(100), torch.randn(120), torch.randn(90)]
    out = waveform_collate(batch)
    assert out.shape == (3, 90)


def test_precompute_roundtrip(tmp_path):
    waves = [torch.randn(8000) for _ in range(3)]
    front = LogMelSpectrogram(n_mels=32)
    paths = precompute_folder(waves, tmp_path, front)
    assert len(paths) == 3
    assert all(p.suffix == ".npy" for p in paths)

    ds = PrecomputedMelDataset(tmp_path)
    assert len(ds) == 3
    assert ds[0].shape[0] == 32
    assert isinstance(np.load(paths[0]), np.ndarray)
