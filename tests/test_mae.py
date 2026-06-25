from __future__ import annotations

from resona.models.mae import MaskedSpectrogramModel


def _model():
    return MaskedSpectrogramModel(
        spec_shape=(64, 96),
        patch_size=(16, 16),
        embed_dim=96,
        depth=2,
        num_heads=3,
        decoder_dim=64,
        decoder_depth=1,
        decoder_heads=2,
        mask_ratio=0.75,
    )


def test_mae_forward_returns_scalar_loss(spectrogram):
    out = _model()(spectrogram)
    assert out.loss.dim() == 0
    assert out.loss.item() > 0
    assert out.pred.shape == (2, 24, 256)
    assert out.mask.shape == (2, 24)


def test_mae_loss_backward(spectrogram):
    model = _model()
    out = model(spectrogram)
    out.loss.backward()
    assert model.decoder_pred.weight.grad is not None


def test_mae_encode_no_mask(spectrogram):
    model = _model()
    feats = model.encode(spectrogram)
    assert feats.shape == (2, 24, 96)


def test_mae_custom_mask_ratio(spectrogram):
    model = _model()
    out = model(spectrogram, mask_ratio=0.5)
    # 50% of 24 == 12 masked patches per sample.
    assert int(out.mask.sum().item()) == 2 * 12
