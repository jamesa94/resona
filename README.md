# resona

**resona** is a small toolkit for **self-supervised audio representation
learning** in PyTorch. It bundles a log-mel frontend, a spectrogram transformer
encoder, and pretraining objectives that share the same backbone:

- **Masked-spectrogram modelling** (`MaskedSpectrogramModel`) — MAE-style.
- **Contrastive** (`ContrastiveModel`) — SimCLR/NT-Xent.

Everything runs on CPU with a built-in synthetic dataset.

## Install

```bash
pip install -e ".[dev]"
```

## Quickstart

```python
import torch
from resona import LogMelSpectrogram, MaskedSpectrogramModel

frontend = LogMelSpectrogram(n_mels=64)
model = MaskedSpectrogramModel(spec_shape=(64, 96), mask_ratio=0.75)

wave = torch.randn(8, 15_200)
spec = frontend(wave).unsqueeze(1)
loss = model(spec).loss
loss.backward()
```

Or via the CLI:

```bash
resona pretrain --mode mae --epochs 3 --out mae.pt
```

See `examples/` for runnable scripts.

## License

MIT
