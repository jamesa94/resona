from __future__ import annotations

import torch

from resona.train.ema import cosine_momentum
from resona.train.scheduler import warmup_cosine_schedule


def test_warmup_then_decay():
    param = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([param], lr=1.0)
    sched = warmup_cosine_schedule(opt, warmup_steps=5, total_steps=20)

    lrs = []
    for _ in range(20):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()

    # Warmup ramps up; the peak is near the end of warmup; the tail decays.
    assert lrs[0] < lrs[4]
    assert lrs[-1] < lrs[5]


def test_cosine_momentum_monotonic():
    values = [cosine_momentum(s, 100, base=0.99, final=1.0) for s in range(0, 100, 10)]
    assert values[0] >= 0.99
    assert values[-1] <= 1.0
    assert values == sorted(values)
