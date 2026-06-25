"""Toy linear-probe evaluation of frozen embeddings.

We synthesise a tiny two-class problem (low vs high fundamental frequency),
freeze the encoder, and fit a logistic-regression head on the embeddings. This
mirrors the standard frozen-feature protocol used to evaluate SSL encoders.
"""

from __future__ import annotations

import torch
from torch import nn

from resona import AudioTransformer, Embedder, LogMelSpectrogram
from resona.data import SyntheticTones


def _two_class_dataset(n_per_class: int = 32):
    low = SyntheticTones(num_items=n_per_class, seed=1, duration=0.96)
    high = SyntheticTones(num_items=n_per_class, seed=2, duration=0.96)
    waves = torch.stack(
        [low[i] for i in range(n_per_class)] + [high[i] for i in range(n_per_class)]
    )
    labels = torch.cat([torch.zeros(n_per_class), torch.ones(n_per_class)]).long()
    return waves, labels


def main() -> None:
    frontend = LogMelSpectrogram(n_mels=64, hop_length=160)
    encoder = AudioTransformer(spec_shape=(64, 96), embed_dim=192)
    embedder = Embedder(encoder, frontend)

    waves, labels = _two_class_dataset()
    features = embedder(waves)

    clf = nn.Linear(embedder.output_dim, 2)
    opt = torch.optim.Adam(clf.parameters(), lr=0.05)
    for _ in range(50):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(clf(features), labels)
        loss.backward()
        opt.step()

    acc = (clf(features).argmax(dim=-1) == labels).float().mean().item()
    print(f"linear-probe train accuracy: {acc:.2%}")


if __name__ == "__main__":
    main()
