"""Contrastive (NT-Xent) pretraining on synthetic audio.

Two augmented views of each clip are pulled together while every other clip in
the batch acts as a negative. Use a reasonably large batch size for contrastive
learning; the synthetic default below keeps it small for a quick demo.
"""

from __future__ import annotations

from torch.utils.data import DataLoader

from resona import AudioTransformer, ContrastiveModel, LogMelSpectrogram, Trainer
from resona.augment import TwoView
from resona.data import SyntheticTones, waveform_collate
from resona.utils import seed_everything


def main() -> None:
    seed_everything(0)

    frontend = LogMelSpectrogram(n_mels=64, hop_length=160)
    dataset = SyntheticTones(num_items=128, duration=0.96)
    loader = DataLoader(dataset, batch_size=32, shuffle=True, collate_fn=waveform_collate)

    encoder = AudioTransformer(spec_shape=(64, 96), embed_dim=192)
    model = ContrastiveModel(encoder, proj_dim=128, temperature=0.2)

    trainer = Trainer(
        model,
        mode="contrastive",
        frontend=frontend,
        view_generator=TwoView(),
        warmup_steps=10,
        total_steps=200,
    )
    state = trainer.fit(loader, epochs=5)
    print(f"done: {state.step} steps, final loss {state.history[-1]:.4f}")


if __name__ == "__main__":
    main()
