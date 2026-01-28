#!/usr/bin/env python3
"""
How to run:
  python scripts/debug_pvn_drift_vs_t.py --device cuda --batch_size 1024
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


def _linear_beta_schedule(num_steps: int) -> np.ndarray:
    scale = 1000 / num_steps
    beta_start = scale * 0.0001
    beta_end = scale * 0.02
    return np.linspace(beta_start, beta_end, num_steps, dtype=np.float64)


def _get_sigma_schedule(num_steps: int) -> np.ndarray:
    try:
        from diffusion.gaussian_diffusion import get_named_beta_schedule

        betas = get_named_beta_schedule("linear", num_steps)
    except Exception:
        betas = _linear_beta_schedule(num_steps)
    alphas = 1.0 - betas
    alphacum = np.cumprod(alphas, axis=0)
    return np.sqrt(1.0 - alphacum)


def _sample_eps(
    method_name: str,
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
    if method_name == "GaussianNoiseSampler":
        sampler = GaussianNoiseSampler()
        return sampler.sample(shape, device=device, dtype=dtype)
    if method_name == "PVNNoiseSampler_repo":
        sampler = PVNNoiseSampler(
            alpha=alpha,
            beta=beta,
            clamp_p=clamp_p,
            clamp_v=clamp_v,
            clamp_eps=clamp_eps,
        )
        return sampler.sample(shape, device=device, dtype=dtype)
    if method_name == "PVN_isotropic_current_math":
        return pvn_isotropic_current(
            alpha=alpha,
            beta=beta,
            shape=shape,
            device=device,
            dtype=dtype,
            clamp_p=clamp_p,
            clamp_v=clamp_v,
            clamp_eps=clamp_eps,
        )
    if method_name == "PVN_elementwise_V_math":
        return pvn_elementwise_v(
            alpha=alpha,
            beta=beta,
            shape=shape,
            device=device,
            dtype=dtype,
            clamp_p=clamp_p,
            clamp_v=clamp_v,
            clamp_eps=clamp_eps,
        )
    if method_name == "PVN_elementwise_PV_math":
        return pvn_elementwise_pv(
            alpha=alpha,
            beta=beta,
            shape=shape,
            device=device,
            dtype=dtype,
            clamp_p=clamp_p,
            clamp_v=clamp_v,
            clamp_eps=clamp_eps,
        )
    raise ValueError(f"Unknown method: {method_name}")


def _parse_args() -> argparse.Namespace:
    default_device = "cuda" if torch.cuda.is_available() else "cpu"
    parser = argparse.ArgumentParser(description="Debug PVN drift vs timestep.")
    parser.add_argument("--device", default=default_device)
    parser.add_argument("--dtype", default="float32")
    parser.add_argument("--batch_size", type=int, default=2048)
    parser.add_argument("--image_size", type=int, default=32)
    parser.add_argument("--channels", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=1000)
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

    if use_presets:
        presets = [
            ("ddpm_a2.0_b0.0", 2.0, 0.0),
            ("dlpm_sym_a1.8_b0.0", 1.8, 0.0),
            ("pvn_a1.8_b0.2", 1.8, 0.2),
        ]
    else:
        presets = [("custom", float(args.alpha), float(args.beta))]

    raw_ts = [0, 1, 10, 50, 100, 250, 500, 750, 999]
    max_t = max(0, args.steps - 1)
    ts = [min(t, max_t) for t in raw_ts]
    sigma_schedule = _get_sigma_schedule(args.steps)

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
            _seed_all(args.seed, device)
            eps = _sample_eps(
                method_name,
                alpha=alpha,
                beta=beta,
                shape=shape,
                device=device,
                dtype=dtype,
                clamp_p=args.clamp_p,
                clamp_v=args.clamp_v,
                clamp_eps=args.clamp_eps,
            )

            eps_dc = eps.detach().float().cpu().mean(dim=(1, 2, 3))
            rows = []
            print(f"[preset={preset_name} method={method_name}]")
            for t in ts:
                sigma_t = float(sigma_schedule[t])
                x_dc = eps_dc * sigma_t
                x_dc_mean = x_dc.mean().item()
                x_dc_std = x_dc.std(unbiased=False).item()
                x_dc_p99 = torch.quantile(x_dc, torch.tensor(0.99)).item()
                x_dc_p999 = torch.quantile(x_dc, torch.tensor(0.999)).item()
                print(
                    f"t={t:4d} sigma_t={sigma_t:9.6f} "
                    f"x_dc_mean={x_dc_mean: .6e} "
                    f"x_dc_std={x_dc_std: .6e} "
                    f"x_dc_p99={x_dc_p99: .6e} "
                    f"x_dc_p999={x_dc_p999: .6e}"
                )
                rows.append(
                    {
                        "t": int(t),
                        "sigma_t": sigma_t,
                        "x_dc_mean": x_dc_mean,
                        "x_dc_std": x_dc_std,
                        "x_dc_p99": x_dc_p99,
                        "x_dc_p999": x_dc_p999,
                    }
                )

            result = {
                "preset": preset_name,
                "method": method_name,
                "alpha": alpha,
                "beta": beta,
                "clamps": {
                    "clamp_p": args.clamp_p,
                    "clamp_v": args.clamp_v,
                    "clamp_eps": args.clamp_eps,
                },
                "steps": args.steps,
                "rows": rows,
            }
            print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
