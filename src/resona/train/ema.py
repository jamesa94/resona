"""Momentum schedules for EMA target networks."""

from __future__ import annotations

import math


def cosine_momentum(
    step: int, total_steps: int, *, base: float = 0.99, final: float = 1.0
) -> float:
    """Anneal the EMA momentum from ``base`` to ``final`` on a cosine curve.

    BYOL-style training benefits from a momentum that starts lower (so the
    target tracks the fast-moving online network early) and approaches 1.0 as
    training stabilises.
    """
    if total_steps <= 1:
        return final
    progress = min(max(step / (total_steps - 1), 0.0), 1.0)
    return final - (final - base) * (math.cos(math.pi * progress) + 1.0) / 2.0
