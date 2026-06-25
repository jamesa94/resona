# Design notes

A few decisions in resona are deliberate and worth explaining, because the
obvious alternative is often the one most reference implementations reach for.

## A pure-PyTorch frontend

Most audio SSL code computes mel spectrograms with `torchaudio` or `librosa`.
Both are great, but they pull in heavy/finicky dependencies and break the
autograd graph (librosa) or couple you to a specific backend (`torchaudio`'s
Kaldi compliance path). resona builds the mel filterbank itself (Slaney by
default, HTK optional) on top of `torch.stft`. The result:

- the core install is just `torch` + `numpy`;
- the frontend is fully differentiable;
- spectrograms line up numerically with librosa's defaults.

The cost is that we re-derive the filterbank maths, but that lives in one small,
heavily-tested module ([`melscale.py`](../src/resona/frontend/melscale.py)).

## One encoder, three objectives

Masked modelling, contrastive learning and BYOL are usually shipped as separate
repos. They share far more than they differ: the same patch embedding, the same
positional scheme, the same transformer. resona factors the shared backbone into
`AudioTransformer` and keeps each objective to a thin head + loss. Adding a new
objective is a single new file under `resona.models`.

## Masking returns indices, not just a masked tensor

`random_masking` returns the visible tokens **and** `ids_restore`. Keeping the
restore indices means the decoder can scatter learnable mask tokens back into the
exact original positions with a single `gather`, which is both faster and less
error-prone than tracking masks by hand. This mirrors the original MAE design and
is the part most worth getting right.

## `norm_pix_loss` on by default

Normalising each target patch to zero-mean/unit-variance before the MSE makes the
reconstruction target scale-invariant and empirically improves the learned
features. It is on by default but can be switched off per call.

## EMA momentum is scheduled, not fixed

BYOL collapses easily if the target moves too slowly early in training. resona
anneals the momentum from `0.99` toward `1.0` on a cosine curve
([`ema.py`](../src/resona/train/ema.py)) so the target tracks the online network
while it is still moving fast, then stabilises.

## Known trade-offs

- The encoder bakes in a fixed patch grid, so variable-length clips are
  cropped/padded rather than handled natively. This keeps shapes static and the
  code simple; a fully convolutional or windowed variant would lift the
  restriction at the cost of complexity.
- `structured_masking` uses the per-sample minimum kept-count to keep tensor
  shapes static across a batch. With very aggressive ratios this can keep a few
  extra tokens for some samples. <!-- TODO: revisit ragged masking for large batches -->
