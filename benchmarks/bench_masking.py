"""Micro-benchmark comparing random vs structured masking.

python benchmarks/bench_masking.py
"""

from __future__ import annotations

import time

import torch

from resona.masking import random_masking, structured_masking


def bench_random(tokens: torch.Tensor, repeats: int = 200) -> float:
    start = time.perf_counter()
    for _ in range(repeats):
        random_masking(tokens, 0.75)
    return (time.perf_counter() - start) / repeats * 1e3


def bench_structured(tokens: torch.Tensor, grid, repeats: int = 200) -> float:
    start = time.perf_counter()
    for _ in range(repeats):
        structured_masking(tokens, grid, time_ratio=0.5, freq_ratio=0.3)
    return (time.perf_counter() - start) / repeats * 1e3


def main() -> None:
    grid = (8, 64)
    tokens = torch.randn(32, grid[0] * grid[1], 192)
    print(f"random masking:     {bench_random(tokens):.3f} ms/call")
    print(f"structured masking: {bench_structured(tokens, grid):.3f} ms/call")


if __name__ == "__main__":
    main()
