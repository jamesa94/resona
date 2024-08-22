"""Offline log-mel precomputation.

For large corpora it is far cheaper to compute spectrograms once and stream the
``.npy`` files during training than to recompute them every epoch. This module
provides a small helper and a :class:`PrecomputedMelDataset` reader.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

from ..frontend.mel import LogMelSpectrogram


def precompute_folder(
    waveforms: list[Tensor],
    out_dir: str | Path,
    frontend: LogMelSpectrogram,
    *,
    prefix: str = "mel",
) -> list[Path]:
    """Compute and save log-mel spectrograms for a list of waveforms.

    Returns the list of written ``.npy`` paths.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    frontend.eval()
    with torch.no_grad():
        for i, wave in enumerate(waveforms):
            mel = frontend(wave).cpu().numpy().astype(np.float32)
            path = out / f"{prefix}_{i:06d}.npy"
            np.save(path, mel)
            paths.append(path)
    return paths


class PrecomputedMelDataset(Dataset):
    """Load log-mel spectrograms saved as ``.npy`` files."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.files = sorted(self.root.glob("*.npy"))
        if not self.files:
            raise ValueError(f"No .npy spectrograms found under {self.root}")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> Tensor:
        arr = np.load(self.files[index])
        return torch.from_numpy(arr)
