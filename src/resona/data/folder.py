"""Dataset that reads audio files from a directory tree.

Audio loading is delegated to ``soundfile`` (and resampling to ``librosa`` when
available). Both are optional dependencies, so the import is deferred and a
helpful error is raised only if someone actually constructs the dataset without
them installed. This keeps the core install lean.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import Dataset

_AUDIO_SUFFIXES = {".wav", ".flac", ".ogg", ".mp3"}


def _load_audio(path: Path, target_sr: int) -> Tensor:
    try:
        import soundfile as sf
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "Reading audio files requires 'soundfile'. Install resona[audio]."
        ) from exc

    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    wave = torch.from_numpy(data).mean(dim=1)  # downmix to mono

    if sr != target_sr:
        try:
            import librosa
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                f"File sample rate {sr} != {target_sr}; install 'librosa' to resample."
            ) from exc
        resampled = librosa.resample(wave.numpy(), orig_sr=sr, target_sr=target_sr)
        wave = torch.from_numpy(resampled)
    return wave


class AudioFolder(Dataset):
    """Recursively index audio files under ``root`` and load them on demand."""

    def __init__(self, root: str | Path, *, sample_rate: int = 16_000) -> None:
        self.root = Path(root)
        self.sample_rate = sample_rate
        if not self.root.exists():
            raise FileNotFoundError(self.root)
        self.files = sorted(p for p in self.root.rglob("*") if p.suffix.lower() in _AUDIO_SUFFIXES)
        if not self.files:
            raise ValueError(f"No audio files found under {self.root}")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> Tensor:
        return _load_audio(self.files[index], self.sample_rate)
