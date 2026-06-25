"""Micro-benchmark for the log-mel frontend.

Measures throughput (clips/second) of :class:`LogMelSpectrogram` for a few batch
sizes. Useful for spotting regressions in the STFT/filterbank path.

    python benchmarks/bench_frontend.py
"""

from __future__ import annotations

import time

import torch

from resona import LogMelSpectrogram


def bench(batch_size: int, *, repeats: int = 20) -> float:
    front = LogMelSpectrogram(n_mels=64)
    wave = torch.randn(batch_size, 16_000)
    front(wave)  # warm-up

    start = time.perf_counter()
    for _ in range(repeats):
        front(wave)
    elapsed = time.perf_counter() - start
    return (batch_size * repeats) / elapsed


def main() -> None:
    print(f"{'batch':>8} {'clips/s':>12}")
    for batch_size in (1, 8, 32, 64):
        rate = bench(batch_size)
        print(f"{batch_size:>8} {rate:>12.1f}")


if __name__ == "__main__":
    main()
