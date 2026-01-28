#!/usr/bin/env python3
"""
How to run:
  python scripts/debug_pvn_noise_stats.py --device cuda --batch_size 2048
  python scripts/debug_pvn_noise_stats.py --device cuda --batch_size 2048 --clamp_v 5 --clamp_eps 20
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

# Ensure repo imports work when executed from arbitrary locations.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from diffusion.noise_samplers import GaussianNoiseSampler, PVNNoiseSampler
from tools import levy_stable

QUANTILES = [0.001, 0.01, 0.5, 0.99, 0.999]


def _parse_optional_float(value: str | None) -> float | None:
    if value is None:
        return None
    lowered = value.strip().lower()
    if lowered in ("none", "null"):
        return None
    return float(value)


def _resolve_device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        print("WARNING: CUDA requested but not available; using CPU.", file=sys.stderr)
        return torch.device("cpu")
    return torch.device(requested)


def _seed_all(seed: int, device: torch.device) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)


def _summary_stats(values: torch.Tensor) -> dict:
    values_cpu = values.float().cpu()
    mean = values_cpu.mean().item()
    std = values_cpu.std(unbiased=False).item()
    q_tensor = torch.tensor(QUANTILES, dtype=values_cpu.dtype)
    quantiles = torch.quantile(values_cpu, q_tensor).tolist()
    return {"mean": mean, "std": std, "quantiles": quantiles}


def _corrcoef(x: torch.Tensor, y: torch.Tensor) -> float:
    x = x.float()
    y = y.float()
    xm = x.mean()
    ym = y.mean()
    x_centered = x - xm
    y_centered = y - ym
    num = (x_centered * y_centered).mean()
    denom = x_centered.std(unbiased=False) * y_centered.std(unbiased=False) + 1e-12
    return (num / denom).item()


def _cross_pixel_corrs(eps: torch.Tensor) -> dict:
    eps_cpu = eps.float().cpu()
    batch = eps_cpu.shape[0]
    flat = eps_cpu.reshape(batch, -1)
    d = flat.shape[1]
    base_indices = [0, 1, 10, 100, 1000]
    idxs = [idx % d for idx in base_indices]
    corr_pairs = [(0, 1), (0, 2), (0, 3), (0, 4)]
    corrs = {"indices": idxs}
    for a, b in corr_pairs:
        corrs[f"corr_{a}_{b}"] = _corrcoef(flat[:, idxs[a]], flat[:, idxs[b]])
    return corrs


def _pvn_coeffs(alpha: float, beta: float, device: torch.device, dtype: torch.dtype):
    alpha_t = torch.as_tensor(alpha, dtype=dtype, device=device)
    beta_t = torch.as_tensor(beta, dtype=dtype, device=device)
    abs_beta = beta_t.abs()
    eta = (1.0 - abs_beta) ** (1.0 / alpha_t)
    theta = torch.sign(beta_t) * abs_beta ** (1.0 / alpha_t)
    c_p = 2.0 * torch.cos(torch.pi * alpha_t / 4.0) ** (2.0 / alpha_t)
    return eta, theta, c_p


def _clamp_p(p: torch.Tensor, clamp_p: float | None) -> torch.Tensor:
    p = torch.clamp(p, min=0.0)
    if clamp_p is not None:
        p = torch.clamp(p, 0.0, float(clamp_p))
    return p


def _clamp_v(v: torch.Tensor, clamp_v: float | None) -> torch.Tensor:
    if clamp_v is not None:
        v = torch.clamp(v, -float(clamp_v), float(clamp_v))
    return v


def _clamp_eps(eps: torch.Tensor, clamp_eps: float | None) -> torch.Tensor:
    if clamp_eps is not None:
        eps = torch.clamp(eps, -float(clamp_eps), float(clamp_eps))
    return eps


def pvn_isotropic_current(
    *,
    alpha: float,
    beta: float,
    shape: tuple[int, ...],
    device: torch.device,
    dtype: torch.dtype,
    clamp_p: float | None,
    clamp_v: float | None,
    clamp_eps: float | None,
) -> torch.Tensor:
    if abs(alpha - 2.0) < 1e-12:
        return _clamp_eps(torch.randn(shape, device=device, dtype=dtype), clamp_eps)
    eta, theta, c_p = _pvn_coeffs(alpha, beta, device, dtype)
    batch = shape[0]
    extra_dims = shape[1:]

    p_1d = levy_stable.rvs(
        alpha=alpha / 2.0,
        beta=1.0,
        size=(batch,),
        loc=0.0,
        scale=c_p,
        device=device,
        dtype=dtype,
    )
    p_1d = _clamp_p(p_1d, clamp_p)
    p = (
        p_1d.view((batch,) + (1,) * len(extra_dims)).expand(shape)
        if extra_dims
        else p_1d
    )

    v_1d = levy_stable.rvs(
        alpha=alpha,
        beta=1.0,
        size=(batch,),
        loc=0.0,
        scale=1.0,
        device=device,
        dtype=dtype,
    )
    v_1d = _clamp_v(v_1d, clamp_v)
    v = (
        v_1d.view((batch,) + (1,) * len(extra_dims)).expand(shape)
        if extra_dims
        else v_1d
    )

    n = torch.randn(shape, device=device, dtype=dtype)
    eps = eta * torch.sqrt(p) * n + theta * v
    return _clamp_eps(eps, clamp_eps)


def pvn_elementwise_v(
    *,
    alpha: float,
    beta: float,
    shape: tuple[int, ...],
    device: torch.device,
    dtype: torch.dtype,
    clamp_p: float | None,
    clamp_v: float | None,
    clamp_eps: float | None,
) -> torch.Tensor:
    if abs(alpha - 2.0) < 1e-12:
        return _clamp_eps(torch.randn(shape, device=device, dtype=dtype), clamp_eps)
    eta, theta, c_p = _pvn_coeffs(alpha, beta, device, dtype)
    batch = shape[0]
    extra_dims = shape[1:]

    p_1d = levy_stable.rvs(
        alpha=alpha / 2.0,
        beta=1.0,
        size=(batch,),
        loc=0.0,
        scale=c_p,
        device=device,
        dtype=dtype,
    )
    p_1d = _clamp_p(p_1d, clamp_p)
    p = (
        p_1d.view((batch,) + (1,) * len(extra_dims)).expand(shape)
        if extra_dims
        else p_1d
    )

    v = levy_stable.rvs(
        alpha=alpha,
        beta=1.0,
        size=shape,
        loc=0.0,
        scale=1.0,
        device=device,
        dtype=dtype,
    )
    v = _clamp_v(v, clamp_v)

    n = torch.randn(shape, device=device, dtype=dtype)
    eps = eta * torch.sqrt(p) * n + theta * v
    return _clamp_eps(eps, clamp_eps)


def pvn_elementwise_pv(
    *,
    alpha: float,
    beta: float,
    shape: tuple[int, ...],
    device: torch.device,
    dtype: torch.dtype,
    clamp_p: float | None,
    clamp_v: float | None,
    clamp_eps: float | None,
) -> torch.Tensor:
    if abs(alpha - 2.0) < 1e-12:
        return _clamp_eps(torch.randn(shape, device=device, dtype=dtype), clamp_eps)
    eta, theta, c_p = _pvn_coeffs(alpha, beta, device, dtype)

    p = levy_stable.rvs(
        alpha=alpha / 2.0,
        beta=1.0,
        size=shape,
        loc=0.0,
        scale=c_p,
        device=device,
        dtype=dtype,
    )
    p = _clamp_p(p, clamp_p)

    v = levy_stable.rvs(
        alpha=alpha,
        beta=1.0,
        size=shape,
        loc=0.0,
        scale=1.0,
        device=device,
        dtype=dtype,
    )
    v = _clamp_v(v, clamp_v)

    n = torch.randn(shape, device=device, dtype=dtype)
    eps = eta * torch.sqrt(p) * n + theta * v
    return _clamp_eps(eps, clamp_eps)


def _run_method(
    *,
    preset_name: str,
    method_name: str,
    alpha: float,
    beta: float,
    shape: tuple[int, ...],
    device: torch.device,
    dtype: torch.dtype,
    clamp_p: float | None,
    clamp_v: float | None,
    clamp_eps: float | None,
    seed: int,
) -> None:
    _seed_all(seed, device)

    if method_name == "GaussianNoiseSampler":
        sampler = GaussianNoiseSampler()
        eps = sampler.sample(shape, device=device, dtype=dtype)
    elif method_name == "PVNNoiseSampler_repo":
        sampler = PVNNoiseSampler(
            alpha=alpha,
            beta=beta,
            clamp_p=clamp_p,
            clamp_v=clamp_v,
            clamp_eps=clamp_eps,
        )
        eps = sampler.sample(shape, device=device, dtype=dtype)
    elif method_name == "PVN_isotropic_current_math":
        eps = pvn_isotropic_current(
            alpha=alpha,
            beta=beta,
            shape=shape,
            device=device,
            dtype=dtype,
            clamp_p=clamp_p,
            clamp_v=clamp_v,
            clamp_eps=clamp_eps,
        )
    elif method_name == "PVN_elementwise_V_math":
        eps = pvn_elementwise_v(
            alpha=alpha,
            beta=beta,
            shape=shape,
            device=device,
            dtype=dtype,
            clamp_p=clamp_p,
            clamp_v=clamp_v,
            clamp_eps=clamp_eps,
        )
    elif method_name == "PVN_elementwise_PV_math":
        eps = pvn_elementwise_pv(
            alpha=alpha,
            beta=beta,
            shape=shape,
            device=device,
            dtype=dtype,
            clamp_p=clamp_p,
            clamp_v=clamp_v,
            clamp_eps=clamp_eps,
        )
    else:
        raise ValueError(f"Unknown method: {method_name}")

    eps_cpu = eps.detach().float().cpu()
    dc = eps_cpu.mean(dim=(1, 2, 3))
    std = eps_cpu.std(dim=(1, 2, 3), unbiased=False)
    ratio = dc.abs() / (std + 1e-12)

    dc_stats = _summary_stats(dc)
    std_stats = _summary_stats(std)
    ratio_stats = _summary_stats(ratio)

    result = {
        "preset": preset_name,
        "method": method_name,
        "alpha": alpha,
        "beta": beta,
        "clamps": {"clamp_p": clamp_p, "clamp_v": clamp_v, "clamp_eps": clamp_eps},
        "dc": dc_stats,
        "std": std_stats,
        "ratio": ratio_stats,
        "global_mean": eps_cpu.mean().item(),
        "per_channel_mean": eps_cpu.mean(dim=(0, 2, 3)).tolist(),
        "cross_pixel_corrs": _cross_pixel_corrs(eps_cpu),
    }

    print(json.dumps(result, indent=2, sort_keys=True))
    ratio_p99 = ratio_stats["quantiles"][3]
    corr01 = result["cross_pixel_corrs"]["corr_0_1"]
    print(
        f"[preset={preset_name} method={method_name}] "
        f"dc_std={dc_stats['std']:.6g} "
        f"ratio_p99={ratio_p99:.6g} "
        f"corr01={corr01:.6g}"
    )


def _parse_args() -> argparse.Namespace:
    default_device = "cuda" if torch.cuda.is_available() else "cpu"
    parser = argparse.ArgumentParser(description="Debug PVN noise statistics.")
    parser.add_argument("--device", default=default_device)
    parser.add_argument("--dtype", default="float32")
    parser.add_argument("--batch_size", type=int, default=2048)
    parser.add_argument("--image_size", type=int, default=32)
    parser.add_argument("--channels", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--clamp_p", type=_parse_optional_float, default=None)
    parser.add_argument("--clamp_v", type=_parse_optional_float, default=None)
    parser.add_argument("--clamp_eps", type=_parse_optional_float, default=None)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--beta", type=float, default=None)
    parser.add_argument("--presets", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    device = _resolve_device(args.device)

    if args.dtype != "float32":
        raise ValueError("Only float32 is supported for --dtype.")
    dtype = torch.float32

    if args.alpha is None or args.beta is None:
        use_presets = True
    else:
        use_presets = args.presets

    if not use_presets and (args.alpha is None or args.beta is None):
        raise ValueError("Both --alpha and --beta are required unless using presets.")

    shape = (args.batch_size, args.channels, args.image_size, args.image_size)

    presets = []
    if use_presets:
        presets = [
            ("ddpm_a2.0_b0.0", 2.0, 0.0),
            ("dlpm_sym_a1.8_b0.0", 1.8, 0.0),
            ("pvn_a1.8_b0.2", 1.8, 0.2),
        ]
    else:
        presets = [("custom", float(args.alpha), float(args.beta))]

    for preset_name, alpha, beta in presets:
        methods = [
            "PVNNoiseSampler_repo",
            "PVN_isotropic_current_math",
            "PVN_elementwise_V_math",
            "PVN_elementwise_PV_math",
        ]
        if preset_name.startswith("ddpm"):
            methods = ["GaussianNoiseSampler"] + methods

        for method_name in methods:
            _run_method(
                preset_name=preset_name,
                method_name=method_name,
                alpha=alpha,
                beta=beta,
                shape=shape,
                device=device,
                dtype=dtype,
                clamp_p=args.clamp_p,
                clamp_v=args.clamp_v,
                clamp_eps=args.clamp_eps,
                seed=args.seed,
            )


if __name__ == "__main__":
    main()
