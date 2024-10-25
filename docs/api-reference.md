# API reference

This page lists the public surface. Everything below is importable from the
top-level `resona` package unless noted otherwise.

## Frontend

### `LogMelSpectrogram(sample_rate=16000, n_fft=1024, hop_length=160, win_length=None, n_mels=64, f_min=0.0, f_max=None, window="hann", power=2.0, log_offset=1e-6, htk=False, norm="slaney", center=True)`

`nn.Module` mapping waveforms `(..., T)` to log-mel spectrograms
`(..., n_mels, frames)`.

Helper functions in `resona.frontend`: `mel_filterbank`, `hz_to_mel`,
`mel_to_hz`, `get_window`, `spectrogram`.

## Encoder & building blocks

### `AudioTransformer(spec_shape=(64, 96), patch_size=(16, 16), in_chans=1, embed_dim=192, depth=6, num_heads=3, mlp_ratio=4.0, dropout=0.0, use_cls_token=True)`

ViT-style encoder. `forward(spec)` returns token features `(B, N[, +1], D)`.

From `resona.nn`: `SpecPatchEmbed`, `patchify`, `unpatchify`, `grid_shape`,
`build_2d_sincos_pos_embed`, `EncoderBlock`, `ProjectionHead`, `PredictionHead`,
`match_spec_shape`.

## Masking (`resona.masking`)

- `random_masking(x, mask_ratio, *, generator=None) -> MaskResult`
- `structured_masking(x, grid, *, time_ratio=0.0, freq_ratio=0.0, generator=None) -> MaskResult`
- `restore_tokens(kept, mask_token, ids_restore) -> Tensor`
- `MaskResult(kept, mask, ids_restore)` — named tuple.

## Models

### `MaskedSpectrogramModel(...)`

`forward(spec, mask_ratio=None) -> MaeOutput(loss, pred, mask)`. Also
`encode(spec)` for masking-free feature extraction.

### `ContrastiveModel(encoder, *, proj_hidden_dim=512, proj_dim=128, temperature=0.2)`

`forward(view1, view2) -> Tensor` (NT-Xent loss). `embed(spec)`, `project(spec)`.

### `BYOLModel(encoder, *, proj_hidden_dim=512, proj_dim=256, momentum=0.99)`

`forward(view1, view2) -> Tensor`. `update_target(momentum=None)` for the EMA step.

## Losses (`resona.losses`)

- `masked_reconstruction_loss(pred, target, mask, *, norm_pix=True)`
- `nt_xent_loss(z1, z2, *, temperature=0.2)`
- `byol_loss(online_pred, target_proj)`

## Augmentations (`resona.augment`)

`SpecAugment`, `FrequencyMask`, `TimeMask`, `RandomResizeCrop`, `MixupBank`,
`GaussianNoise`, `RandomGain`, `Compose`, `TwoView`.

## Training (`resona.train`)

- `Trainer(model, *, mode="mae", frontend=None, view_generator=None, lr=1.5e-4, weight_decay=0.05, warmup_steps=50, total_steps=1000, grad_clip=1.0, momentum_base=0.99, device="cpu")`
- `warmup_cosine_schedule(optimizer, *, warmup_steps, total_steps, min_lr_ratio=0.0)`
- `cosine_momentum(step, total_steps, *, base=0.99, final=1.0)`
- `save_checkpoint(...)`, `load_checkpoint(...)`

## Embedding

### `Embedder(encoder, frontend=None, *, pooling="mean_max")`

`forward(waveform) -> Tensor`. `output_dim` reports the embedding size.

### `load_pretrained(checkpoint, encoder, frontend=None, *, pooling="mean_max") -> Embedder`

## Data (`resona.data`)

`SyntheticTones`, `AudioFolder`, `PrecomputedMelDataset`, `precompute_folder`,
`waveform_collate`, `fix_length`.

## Config (`resona.config`)

`TrainConfig`, `FrontendConfig`, `ModelConfig`, `OptimConfig`, with
`from_dict`, `from_yaml`, `to_dict`.
