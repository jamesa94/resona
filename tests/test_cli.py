from __future__ import annotations

import resona
from resona.cli import build_parser, main


def test_info_command(capsys):
    assert main(["info"]) == 0
    out = capsys.readouterr().out
    assert resona.__version__ in out


def test_pretrain_command_smoke(tmp_path, capsys):
    ckpt = tmp_path / "model.pt"
    rc = main(
        ["pretrain", "--mode", "mae", "--epochs", "1", "--num-items", "8", "--out", str(ckpt)]
    )
    assert rc == 0
    assert ckpt.exists()
    assert "trained" in capsys.readouterr().out


def test_embed_command_synthetic(capsys):
    assert main(["embed"]) == 0
    assert "embedding shape" in capsys.readouterr().out


def test_parser_requires_subcommand():
    parser = build_parser()
    try:
        parser.parse_args([])
    except SystemExit:
        return
    raise AssertionError("expected SystemExit when no subcommand given")
