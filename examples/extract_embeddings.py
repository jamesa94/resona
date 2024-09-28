"""Extract clip-level embeddings with a (optionally pretrained) encoder.

The :class:`Embedder` wraps the frontend and encoder so you can go straight from
a waveform batch to a fixed-size vector, ready for a downstream classifier or a
nearest-neighbour search.
"""

from __future__ import annotations

import torch

from resona import AudioTransformer, Embedder, LogMelSpectrogram
from resona.data import SyntheticTones


def main() -> None:
    frontend = LogMelSpectrogram(n_mels=64, hop_length=160)
    encoder = AudioTransformer(spec_shape=(64, 96), embed_dim=192)
    embedder = Embedder(encoder, frontend, pooling="mean_max")

    dataset = SyntheticTones(num_items=8, duration=0.96)
    waves = torch.stack([dataset[i] for i in range(len(dataset))])

    embeddings = embedder(waves)
    print(f"embeddings: {tuple(embeddings.shape)} (output_dim={embedder.output_dim})")

    # Cosine-similarity matrix as a sanity check that distinct tones differ.
    normed = torch.nn.functional.normalize(embeddings, dim=-1)
    sim = normed @ normed.t()
    print("pairwise cosine similarity range:", f"[{sim.min():.3f}, {sim.max():.3f}]")


if __name__ == "__main__":
    main()
