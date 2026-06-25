# Examples

Runnable scripts that exercise the full toolkit on the built-in synthetic
dataset — no downloads required. Each finishes in a few seconds on CPU.

| Script | What it shows |
| --- | --- |
| [`pretrain_mae.py`](pretrain_mae.py) | Masked-spectrogram (MAE) pretraining |
| [`pretrain_contrastive.py`](pretrain_contrastive.py) | Contrastive / NT-Xent pretraining |
| [`extract_embeddings.py`](extract_embeddings.py) | Turning waveforms into clip embeddings |
| [`linear_probe.py`](linear_probe.py) | Frozen-feature linear-probe evaluation |

Run any of them directly:

```bash
python examples/pretrain_mae.py
python examples/extract_embeddings.py
```

The `configs/` folder holds small YAML configs you can pass to the CLI:

```bash
resona pretrain --config examples/configs/mae_small.yaml --out mae.pt
```

To train on your own audio, replace `SyntheticTones` with
`AudioFolder("path/to/wavs")` (requires `pip install "resona[audio]"`).
