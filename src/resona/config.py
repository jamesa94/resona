"""Dataclass-based configuration with optional YAML loading.

Configs are plain dataclasses so they work without any third-party dependency;
``pyyaml`` is only needed if you load from a ``.yaml`` file. Unknown keys raise
rather than being silently dropped, which catches typos in config files early.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class FrontendConfig:
    sample_rate: int = 16_000
    n_fft: int = 1024
    hop_length: int = 160
    n_mels: int = 64
    f_min: float = 0.0
    f_max: float | None = None


@dataclass
class ModelConfig:
    spec_shape: tuple[int, int] = (64, 96)
    patch_size: tuple[int, int] = (16, 16)
    embed_dim: int = 192
    depth: int = 6
    num_heads: int = 3
    mask_ratio: float = 0.75


@dataclass
class OptimConfig:
    lr: float = 1.5e-4
    weight_decay: float = 0.05
    warmup_steps: int = 50
    total_steps: int = 1_000
    epochs: int = 5
    batch_size: int = 16


@dataclass
class TrainConfig:
    mode: str = "mae"
    seed: int = 42
    frontend: FrontendConfig = field(default_factory=FrontendConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrainConfig:
        return _from_dict(cls, data)

    @classmethod
    def from_yaml(cls, path: str | Path) -> TrainConfig:
        try:
            import yaml
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError("Loading YAML configs requires 'pyyaml'.") from exc
        with open(path, encoding="utf-8") as fh:
            return cls.from_dict(yaml.safe_load(fh) or {})

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _from_dict(cls: type, data: dict[str, Any]) -> Any:
    """Recursively build a (possibly nested) dataclass, rejecting stray keys.

    Nested dataclasses are detected through each field's ``default_factory``
    rather than its annotation, so the helper works even with PEP 563 string
    annotations (``from __future__ import annotations``).
    """
    if not dataclasses.is_dataclass(cls):
        return data
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(data) - set(fields)
    if unknown:
        raise ValueError(f"Unknown config keys for {cls.__name__}: {sorted(unknown)}")

    kwargs: dict[str, Any] = {}
    for name, value in data.items():
        factory = fields[name].default_factory
        is_nested = factory is not dataclasses.MISSING and dataclasses.is_dataclass(factory)
        if is_nested and isinstance(value, dict):
            kwargs[name] = _from_dict(factory, value)  # type: ignore[arg-type]
        elif isinstance(value, list):
            kwargs[name] = tuple(value)
        else:
            kwargs[name] = value
    return cls(**kwargs)
