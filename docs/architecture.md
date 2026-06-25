# Architecture

resona is organised as a stack of small, independently testable layers. Data
flows from raw waveforms to representations through the same path regardless of
which pretraining objective you pick.

```
waveform (B, T)
   │
   ▼  resona.frontend.LogMelSpectrogram   (torch.stft + Slaney/HTK filterbank)
log-mel spectrogram (B, 1, F, T)
   │
   ▼  resona.nn.SpecPatchEmbed            (strided conv -> patch tokens)
patch tokens (B, N, D)  + 2-D sin-cos positional embeddings
   │
   ▼  resona.nn.AudioTransformer          (pre-norm transformer blocks)
token features (B, N, D)
   │
   ├── MAE: mask -> encode visible -> decode -> reconstruct masked patches
   ├── Contrastive: pool -> project -> NT-Xent over two views
   └── BYOL: pool -> project -> predict EMA target
```

## Layers

### Frontend (`resona.frontend`)

`LogMelSpectrogram` wraps `torch.stft` and a mel filterbank built in
[`melscale.py`](../src/resona/frontend/melscale.py). The filterbank is registered
as a non-persistent buffer, so it follows the module across devices and dtypes.
Because the whole path is differentiable, you can in principle backprop into the
waveform — useful for adversarial or analysis work.

### Patch & position (`resona.nn.patch`, `resona.nn.pos_embed`)

Spectrograms are cut into a `(freq, time)` grid of patches. `patchify` /
`unpatchify` provide the flatten/restore pair used by the reconstruction loss,
while `SpecPatchEmbed` is the learned projection used by the encoder. Positions
use fixed 2-D sine-cosine embeddings so pretraining and inference always agree.

### Encoder (`resona.nn.transformer`)

`AudioTransformer` is a standard pre-norm ViT over patch tokens with an optional
class token. The block stack is shared by all three objectives; only the heads
differ.

### Masking (`resona.masking`)

`random_masking` implements the MAE shuffle/gather trick; `structured_masking`
masks whole time/frequency strips. Both return a `MaskResult` with the visible
tokens, a binary mask and the restore indices.

### Objectives (`resona.models`)

- `MaskedSpectrogramModel` — encoder + lightweight decoder + masked MSE.
- `ContrastiveModel` — encoder + projection head + NT-Xent.
- `BYOLModel` — online/target encoders, predictor, EMA update.

### Training (`resona.train`)

`Trainer` owns the optimizer, the warmup-cosine schedule and (for BYOL) the EMA
momentum schedule. It accepts waveforms or precomputed spectrograms and coerces
them to the encoder's expected shape via `match_spec_shape`.

## Why these boundaries?

Each layer has a single responsibility and a small, typed interface, so you can
reuse the frontend without the encoder, swap the encoder without touching the
losses, or add a fourth objective by writing one new module under
`resona.models`. See [design-notes.md](design-notes.md) for the rationale behind
the trickier choices.
