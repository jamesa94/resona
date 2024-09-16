"""Command-line interface for resona.

Subcommands:

* ``resona pretrain`` - run a short pretraining job (synthetic data by default).
* ``resona embed`` - extract an embedding from an audio file.
* ``resona info`` - print version and default configuration.

The CLI uses only the standard library ``argparse`` so importing it is cheap.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from . import __version__
from .config import TrainConfig
from .data.collate import waveform_collate
from .data.synthetic import SyntheticTones
from .embed import Embedder
from .frontend.mel import LogMelSpectrogram
from .models.byol import BYOLModel
from .models.contrastive import ContrastiveModel
from .models.mae import MaskedSpectrogramModel
from .nn.transformer import AudioTransformer
from .train.checkpoint import save_checkpoint
from .train.trainer import Trainer
from .utils.seed import seed_everything


def _build_model(cfg: TrainConfig):
    m = cfg.model
    if cfg.mode == "mae":
        return MaskedSpectrogramModel(
            spec_shape=m.spec_shape,
            patch_size=m.patch_size,
            embed_dim=m.embed_dim,
            depth=m.depth,
            num_heads=m.num_heads,
            mask_ratio=m.mask_ratio,
        )
    encoder = AudioTransformer(
        spec_shape=m.spec_shape,
        patch_size=m.patch_size,
        embed_dim=m.embed_dim,
        depth=m.depth,
        num_heads=m.num_heads,
    )
    return ContrastiveModel(encoder) if cfg.mode == "contrastive" else BYOLModel(encoder)


def _frontend(cfg: TrainConfig) -> LogMelSpectrogram:
    f = cfg.frontend
    return LogMelSpectrogram(
        sample_rate=f.sample_rate,
        n_fft=f.n_fft,
        hop_length=f.hop_length,
        n_mels=f.n_mels,
        f_min=f.f_min,
        f_max=f.f_max,
    )


def cmd_pretrain(args: argparse.Namespace) -> int:
    cfg = TrainConfig.from_yaml(args.config) if args.config else TrainConfig(mode=args.mode)
    seed_everything(cfg.seed)

    frontend = _frontend(cfg)
    frames = cfg.model.spec_shape[1]
    duration = (frames * cfg.frontend.hop_length) / cfg.frontend.sample_rate
    dataset = SyntheticTones(
        num_items=args.num_items,
        sample_rate=cfg.frontend.sample_rate,
        duration=duration,
    )
    loader = DataLoader(
        dataset, batch_size=cfg.optim.batch_size, shuffle=True, collate_fn=waveform_collate
    )

    model = _build_model(cfg)
    trainer = Trainer(
        model,
        mode=cfg.mode,
        frontend=frontend,
        lr=cfg.optim.lr,
        warmup_steps=cfg.optim.warmup_steps,
        total_steps=cfg.optim.total_steps,
    )
    state = trainer.fit(loader, epochs=args.epochs)
    print(f"trained {state.step} steps, final loss {state.history[-1]:.4f}")

    if args.out:
        save_checkpoint(args.out, model, step=state.step)
        print(f"saved checkpoint to {args.out}")
    return 0


def cmd_embed(args: argparse.Namespace) -> int:
    cfg = TrainConfig(mode="contrastive")
    encoder = AudioTransformer(
        spec_shape=cfg.model.spec_shape,
        patch_size=cfg.model.patch_size,
        embed_dim=cfg.model.embed_dim,
        depth=cfg.model.depth,
        num_heads=cfg.model.num_heads,
    )
    embedder = Embedder(encoder, _frontend(cfg))

    if args.audio:
        from .data.folder import _load_audio

        wave = _load_audio(Path(args.audio), cfg.frontend.sample_rate).unsqueeze(0)
    else:
        wave = SyntheticTones(num_items=1)[0].unsqueeze(0)

    emb = embedder(wave)
    print(f"embedding shape: {tuple(emb.shape)} (dim={embedder.output_dim})")
    print(f"l2 norm: {torch.linalg.norm(emb, dim=-1).item():.4f}")
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    cfg = TrainConfig()
    print(f"resona {__version__}")
    print(f"torch {torch.__version__}")
    print(f"default frontend: {cfg.frontend}")
    print(f"default model: {cfg.model}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="resona", description="Self-supervised audio toolkit")
    parser.add_argument("--version", action="version", version=f"resona {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("pretrain", help="run a short pretraining job")
    p_train.add_argument("--mode", choices=["mae", "contrastive", "byol"], default="mae")
    p_train.add_argument("--config", type=str, default=None, help="YAML config path")
    p_train.add_argument("--epochs", type=int, default=1)
    p_train.add_argument("--num-items", type=int, default=32)
    p_train.add_argument("--out", type=str, default=None, help="checkpoint output path")
    p_train.set_defaults(func=cmd_pretrain)

    p_embed = sub.add_parser("embed", help="extract an embedding")
    p_embed.add_argument("--audio", type=str, default=None, help="audio file (else synthetic)")
    p_embed.set_defaults(func=cmd_embed)

    p_info = sub.add_parser("info", help="print version and defaults")
    p_info.set_defaults(func=cmd_info)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
