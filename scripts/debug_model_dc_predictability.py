#!/usr/bin/env python3
"""
How to run:
  python scripts/debug_model_dc_predictability.py --config config/cifar10-ddpm-pvn.toml --ckpt runs/.../checkpoints/last.pt --device cuda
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

from core.openai_ddpm import build_model_and_diffusion
from datasets.loaders import build_dataloaders
from diffusion.noise_samplers import PVNNoiseSampler

QUANTILES = [0.001, 0.01, 0.5, 0.99, 0.999]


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


def _get(cfg: dict, path: str, default=None):
    current = cfg
    for key in path.split("."):
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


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


def _extract_x_y(batch):
    if isinstance(batch, (list, tuple)):
        if len(batch) >= 2:
            return batch[0], batch[1]
        if len(batch) == 1:
            return batch[0], None
    if isinstance(batch, dict):
        for key in ("x", "image", "images", "data"):
            if key in batch:
                return batch[key], batch.get("y")
    return batch, None


def _load_config(path: str, overrides: list[str] | None) -> dict:
    try:
        from core.config import apply_overrides, load_config

        cfg = load_config(path, overrides or [])
        if overrides:
            cfg = apply_overrides(cfg, overrides)
        return cfg
    except Exception:
        try:
            import tomllib
        except ModuleNotFoundError:  # pragma: no cover
            import tomli as tomllib

        with open(path, "rb") as f:
            cfg = tomllib.load(f)
        return cfg


def _parse_args() -> argparse.Namespace:
    default_device = "cuda" if torch.cuda.is_available() else "cpu"
    parser = argparse.ArgumentParser(description="Debug model DC predictability.")
    parser.add_argument("--config", default="config/cifar10-ddpm-pvn.toml")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--device", default=default_device)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--n_batches", type=int, default=2)
    parser.add_argument("--override", action="append", default=[])
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    device = _resolve_device(args.device)

    cfg = _load_config(args.config, args.override)
    seed = int(_get(cfg, "run.seed", 0))
    _seed_all(seed, device)

    model, diffusion = build_model_and_diffusion(cfg)
    model = model.to(device)
    model.eval()

    checkpoint = torch.load(args.ckpt, map_location=device)
    state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    model.load_state_dict(state)

    data_cfg = cfg.get("data", {}) if isinstance(cfg.get("data"), dict) else {}
    batch_size = (
        int(args.batch_size)
        if args.batch_size is not None
        else int(_get(cfg, "loader.batch_size", 64))
    )
    loaders, _ = build_dataloaders(
        name=_get(cfg, "data.name"),
        root=_get(cfg, "data.root"),
        batch_size=batch_size,
        num_workers=int(_get(cfg, "loader.num_workers", 0)),
        val_split=int(_get(cfg, "data.val_split", 0)),
        seed=seed,
        augment=bool(_get(cfg, "data.augment", True)),
        output_range=_get(cfg, "data.output_range", "-1,1"),
        image_size=_get(cfg, "data.image_size"),
        download=bool(_get(cfg, "data.download", True)),
        pin_memory=bool(_get(cfg, "loader.pin_memory", True)),
        persistent_workers=bool(_get(cfg, "loader.persistent_workers", True)),
        drop_last=bool(_get(cfg, "loader.drop_last", True)),
        imbalance_factor=data_cfg.get("imbalance_factor", None),
        imbalance_type=data_cfg.get("imbalance_type", "exp"),
    )
    train_loader = loaders["train"]

    use_labels = bool(
        _get(cfg, "training.use_labels", False)
        or _get(cfg, "model.class_cond", False)
        or _get(cfg, "model.num_classes") is not None
    )

    noise_sampler = getattr(diffusion, "noise_sampler", None)
    if noise_sampler is None:
        noise_sampler = PVNNoiseSampler(
            alpha=float(_get(cfg, "diffusion.pvn_alpha", 2.0)),
            beta=float(_get(cfg, "diffusion.pvn_beta", 0.0)),
            clamp_p=_get(cfg, "diffusion.pvn_clamp_p"),
            clamp_v=_get(cfg, "diffusion.pvn_clamp_v"),
            clamp_eps=_get(cfg, "diffusion.pvn_clamp_eps"),
        )

    if hasattr(diffusion, "_wrap_model"):
        model_fn = diffusion._wrap_model(model)
        use_scale_timesteps = False
    else:
        model_fn = model
        use_scale_timesteps = hasattr(diffusion, "_scale_timesteps")

    iterator = iter(train_loader)
    with torch.no_grad():
        for batch_idx in range(args.n_batches):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(train_loader)
                batch = next(iterator)

            x0, y = _extract_x_y(batch)
            x0 = x0.to(device)
            model_kwargs = {}
            if use_labels and y is not None:
                model_kwargs["y"] = y.to(device)

            t = torch.randint(0, diffusion.num_timesteps, (x0.shape[0],), device=device)
            eps = noise_sampler.sample_like(x0)

            if hasattr(diffusion, "q_sample"):
                x_t = diffusion.q_sample(x0, t, noise=eps)
            else:
                betas = np.array(_get(cfg, "diffusion.betas", []), dtype=np.float64)
                if betas.size == 0:
                    from diffusion.gaussian_diffusion import get_named_beta_schedule

                    steps = int(_get(cfg, "diffusion.steps", 1000))
                    betas = get_named_beta_schedule("linear", steps)
                alphas = 1.0 - betas
                alphacum = np.cumprod(alphas, axis=0)
                sigma = torch.tensor(np.sqrt(1.0 - alphacum), device=device, dtype=x0.dtype)
                x_t = eps * sigma[t].view(-1, 1, 1, 1)

            t_in = t
            if use_scale_timesteps:
                t_in = diffusion._scale_timesteps(t)

            eps_hat = model_fn(x_t, t_in, **model_kwargs)
            if eps_hat.shape[1] != x0.shape[1]:
                eps_hat = eps_hat[:, : x0.shape[1]]

            eps_dc = eps.mean(dim=(1, 2, 3))
            hat_dc = eps_hat.mean(dim=(1, 2, 3))
            corr = _corrcoef(eps_dc, hat_dc)

            result = {
                "batch": batch_idx,
                "noise_sampler": noise_sampler.__class__.__name__,
                "alpha": _get(cfg, "diffusion.pvn_alpha"),
                "beta": _get(cfg, "diffusion.pvn_beta"),
                "clamps": {
                    "clamp_p": _get(cfg, "diffusion.pvn_clamp_p"),
                    "clamp_v": _get(cfg, "diffusion.pvn_clamp_v"),
                    "clamp_eps": _get(cfg, "diffusion.pvn_clamp_eps"),
                },
                "t": {
                    "min": int(t.min().item()),
                    "max": int(t.max().item()),
                    "mean": float(t.float().mean().item()),
                },
                "eps_dc": _summary_stats(eps_dc),
                "hat_dc": _summary_stats(hat_dc),
                "corr": corr,
            }

            print(json.dumps(result, indent=2, sort_keys=True))
            print(
                f"[batch={batch_idx}] "
                f"eps_dc_std={result['eps_dc']['std']:.6g} "
                f"hat_dc_std={result['hat_dc']['std']:.6g} "
                f"corr={corr:.6g}"
            )


if __name__ == "__main__":
    main()
