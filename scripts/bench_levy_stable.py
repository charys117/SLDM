"""Benchmark sampling speed of torch-based levy_stable vs SciPy on CPU/GPU."""

from __future__ import annotations

import time
from typing import Callable, Literal, Optional

import numpy as np
import torch
from scipy import stats
from tap import Tap

from src.tools import levy_stable


def _torch_generator_for(
    device: torch.device, seed: Optional[int]
) -> Optional[torch.Generator]:
    if seed is None:
        return None
    try:
        gen = torch.Generator(device=device)
    except TypeError:
        gen = torch.Generator()
    gen.manual_seed(seed)
    return gen


def _timeit(
    fn: Callable[[], None],
    sync: Optional[Callable[[], None]] = None,
    repeats: int = 5,
    warmup: int = 1,
):
    for _ in range(warmup):
        fn()
        if sync:
            sync()

    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        if sync:
            sync()
        times.append(time.perf_counter() - start)
    return np.array(times)


def benchmark_torch(
    n: int,
    alpha: float,
    beta: float,
    loc: float,
    scale: float,
    device: torch.device,
    dtype: torch.dtype,
    seed: Optional[int],
    repeats: int,
    warmup: int,
):
    gen = _torch_generator_for(device, seed)

    def sample():
        return levy_stable.rvs(
            alpha,
            beta,
            size=n,
            loc=loc,
            scale=scale,
            parameterization="S1",
            device=device,
            dtype=dtype,
            generator=gen,
        )

    sync = torch.cuda.synchronize if device.type == "cuda" else None
    times = _timeit(sample, sync=sync, repeats=repeats, warmup=warmup)
    return times


def benchmark_scipy(
    n: int,
    alpha: float,
    beta: float,
    loc: float,
    scale: float,
    seed: Optional[int],
    repeats: int,
    warmup: int,
):
    rng = np.random.default_rng(seed)

    def sample():
        return stats.levy_stable.rvs(
            alpha, beta, loc=loc, scale=scale, size=n, random_state=rng
        )

    times = _timeit(sample, repeats=repeats, warmup=warmup)
    return times


def resolve_device(arg: str) -> torch.device:
    if arg == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        else:
            return torch.device("cpu")
    return torch.device(arg)


class Args(Tap):
    n: int = 10_000_000
    alpha: float = 1.5
    beta: float = 0.3
    loc: float = 0.0
    scale: float = 1.0
    dtype: Literal["float32", "float64"] = "float32"
    device: Literal["auto", "cpu", "cuda"] = "auto"
    seed: int = 1234
    repeats: int = 5
    warmup: int = 1


def main():
    args = Args().parse_args()
    device = resolve_device(args.device)
    dtype = torch.float32 if args.dtype == "float32" else torch.float64

    print(
        f"Benchmarking n={args.n}, alpha={args.alpha}, beta={args.beta}, loc={args.loc}, scale={args.scale}, dtype={dtype}, device={device}, seed={args.seed}, repeats={args.repeats}, warmup={args.warmup}"
    )

    def summarize(label: str, times: np.ndarray):
        mean = times.mean()
        std = times.std(ddof=1) if len(times) > 1 else 0.0
        throughput = args.n / mean if mean > 0 else float("inf")
        print(
            f"{label:12s}: mean={mean:.4f}s std={std:.4f}s "
            f"throughput={throughput / 1e6:.3f} M samples/s"
        )

    torch_times = benchmark_torch(
        args.n,
        args.alpha,
        args.beta,
        args.loc,
        args.scale,
        device,
        dtype,
        args.seed,
        args.repeats,
        args.warmup,
    )

    summarize("torch", torch_times)

    scipy_times = benchmark_scipy(
        args.n,
        args.alpha,
        args.beta,
        args.loc,
        args.scale,
        args.seed,
        args.repeats,
        args.warmup,
    )

    summarize("scipy", scipy_times)


if __name__ == "__main__":
    main()
