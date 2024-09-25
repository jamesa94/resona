"""Pretrain a masked-spectrogram model on the built-in synthetic dataset.

Run with::

    python examples/pretrain_mae.py

Everything here is CPU-friendly and finishes in a few seconds; swap
``SyntheticTones`` for ``AudioFolder("path/to/wavs")`` to train on real audio.
"""

from __future__ import annotations

from torch.utils.data import DataLoader

from resona import LogMelSpectrogram, MaskedSpectrogramModel, Trainer
from resona.data import SyntheticTones, waveform_collate
from resona.utils import seed_everything


def main() -> None:
    seed_everything(0)

    frontend = LogMelSpectrogram(n_mels=64, hop_length=160)
    dataset = SyntheticTones(num_items=64, duration=0.96)
    loader = DataLoader(dataset, batch_size=16, shuffle=True, collate_fn=waveform_collate)

    model = MaskedSpectrogramModel(spec_shape=(64, 96), embed_dim=192, mask_ratio=0.75)
    trainer = Trainer(model, mode="mae", frontend=frontend, warmup_steps=10, total_steps=200)

    state = trainer.fit(loader, epochs=5)
    print(f"done: {state.step} steps, final loss {state.history[-1]:.4f}")


if __name__ == "__main__":
    main()
