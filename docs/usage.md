# Usage guide

## Install

```bash
pip install resona             # core: torch + numpy
pip install "resona[audio]"    # + soundfile/librosa to read audio files
pip install "resona[yaml]"     # + pyyaml for config files
pip install "resona[dev]"      # tooling for contributors
```

## The frontend

```python
import torch
from resona import LogMelSpectrogram

frontend = LogMelSpectrogram(sample_rate=16_000, n_mels=64, hop_length=160)
wave = torch.randn(4, 16_000)        # (batch, samples)
mel = frontend(wave)                 # (4, 64, frames)
```

A clip of `T` samples yields `1 + T // hop_length` frames (with default centre
padding). Encoders expect a fixed grid, so either pick clip lengths that match
your `spec_shape` or let `Trainer` / `Embedder` crop-pad for you.

## Pretraining

### Masked-spectrogram (MAE)

```python
from torch.utils.data import DataLoader
from resona import MaskedSpectrogramModel, Trainer
from resona.data import SyntheticTones, waveform_collate

loader = DataLoader(SyntheticTones(num_items=128), batch_size=16,
                    collate_fn=waveform_collate)
model = MaskedSpectrogramModel(spec_shape=(64, 96), mask_ratio=0.75)
Trainer(model, mode="mae", frontend=frontend, total_steps=400).fit(loader, epochs=10)
```

### Contrastive / BYOL

```python
from resona import AudioTransformer, ContrastiveModel, BYOLModel

encoder = AudioTransformer(spec_shape=(64, 96))
contrastive = ContrastiveModel(encoder)            # NT-Xent
byol = BYOLModel(encoder)                          # EMA target
Trainer(contrastive, mode="contrastive", frontend=frontend).fit(loader, epochs=10)
```

## Command line

```bash
resona info                                          # version + defaults
resona pretrain --mode mae --epochs 5 --out mae.pt
resona pretrain --config examples/configs/mae_small.yaml --out mae.pt
resona embed --audio clip.wav
```

## Configs

Configs are plain dataclasses and can be loaded from YAML:

```python
from resona.config import TrainConfig

cfg = TrainConfig.from_yaml("examples/configs/mae_small.yaml")
print(cfg.model.mask_ratio)   # 0.75
```

Unknown keys raise immediately, so typos are caught early.

## Extracting embeddings

```python
from resona import Embedder

embedder = Embedder(encoder, frontend, pooling="mean_max")
vecs = embedder(torch.randn(8, 15_200))     # (8, 384)
```

`pooling` may be `"mean_max"` (default, `2*embed_dim`), `"mean"` or `"cls"`.

## Training on your own audio

```python
from resona.data import AudioFolder

dataset = AudioFolder("path/to/wavs", sample_rate=16_000)   # needs resona[audio]
```

For large corpora, precompute spectrograms once with
`resona.data.precompute_folder` and stream them via `PrecomputedMelDataset`.
