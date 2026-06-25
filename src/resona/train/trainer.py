"""A small, dependency-light training loop for the SSL objectives.

The :class:`Trainer` is deliberately compact: it owns the optimizer, the LR
schedule and the EMA bookkeeping, and exposes ``fit`` over any iterable of
batches. It supports the three objectives in this toolkit through a single
``mode`` switch so example scripts stay short.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from ..augment.views import TwoView
from ..frontend.mel import LogMelSpectrogram
from ..nn.shape import match_spec_shape
from .ema import cosine_momentum
from .scheduler import warmup_cosine_schedule

if TYPE_CHECKING:
    from ..models.byol import BYOLModel


@dataclass
class TrainState:
    """Mutable counters tracked across a training run."""

    step: int = 0
    epoch: int = 0
    history: list[float] = field(default_factory=list)


def _model_spec_shape(model: nn.Module) -> tuple[int, int] | None:
    """Best-effort lookup of the ``(freq, time)`` shape a model expects."""
    grid = getattr(model, "grid", None)
    patch_size = getattr(model, "patch_size", None)
    if grid is not None and patch_size is not None:
        gf, gt = grid
        pf, pt = patch_size
        return int(gf * pf), int(gt * pt)
    spec_shape = getattr(getattr(model, "encoder", None), "spec_shape", None)
    if spec_shape is not None:
        return int(spec_shape[0]), int(spec_shape[1])
    return None


class Trainer:
    """Drive self-supervised pretraining for ``mae``, ``contrastive`` or ``byol``."""

    def __init__(
        self,
        model: nn.Module,
        *,
        mode: str = "mae",
        frontend: LogMelSpectrogram | None = None,
        view_generator: TwoView | None = None,
        lr: float = 1.5e-4,
        weight_decay: float = 0.05,
        warmup_steps: int = 50,
        total_steps: int = 1_000,
        grad_clip: float | None = 1.0,
        momentum_base: float = 0.99,
        device: str = "cpu",
    ) -> None:
        if mode not in {"mae", "contrastive", "byol"}:
            raise ValueError(f"unknown mode {mode!r}")
        self.model = model.to(device)
        self.mode = mode
        self.frontend = frontend.to(device) if frontend is not None else None
        self.view_generator = view_generator or TwoView()
        self.device = device
        self.grad_clip = grad_clip
        self.momentum_base = momentum_base
        self.total_steps = total_steps
        self.spec_shape = _model_spec_shape(model)

        self.optimizer = torch.optim.AdamW(
            (p for p in model.parameters() if p.requires_grad),
            lr=lr,
            weight_decay=weight_decay,
            betas=(0.9, 0.95),
        )
        self.scheduler = warmup_cosine_schedule(
            self.optimizer, warmup_steps=warmup_steps, total_steps=total_steps
        )
        self.state = TrainState()

    def _to_spec(self, batch: Tensor) -> Tensor:
        """Turn a batch of waveforms or spectrograms into ``(B, 1, F, T)``."""
        batch = batch.to(self.device)
        if self.frontend is not None and batch.dim() == 2:
            batch = self.frontend(batch)
        if batch.dim() == 3:
            batch = batch.unsqueeze(1)
        if self.spec_shape is not None:
            batch = match_spec_shape(batch, self.spec_shape)
        return batch

    def compute_loss(self, batch: Tensor) -> Tensor:
        spec = self._to_spec(batch)
        if self.mode == "mae":
            return self.model(spec).loss
        view1, view2 = self.view_generator(spec)
        return self.model(view1, view2)

    def training_step(self, batch: Tensor) -> float:
        self.model.train()
        loss = self.compute_loss(batch)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if self.grad_clip is not None:
            nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
        self.optimizer.step()
        self.scheduler.step()

        if self.mode == "byol":
            m = cosine_momentum(self.state.step, self.total_steps, base=self.momentum_base)
            cast("BYOLModel", self.model).update_target(m)

        self.state.step += 1
        value = float(loss.detach().cpu())
        self.state.history.append(value)
        return value

    def fit(self, loader: DataLoader | Iterable[Tensor], *, epochs: int = 1) -> TrainState:
        """Run ``epochs`` passes over ``loader`` and return the final state."""
        for _ in range(epochs):
            for batch in loader:
                self.training_step(batch)
            self.state.epoch += 1
        return self.state
