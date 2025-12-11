from __future__ import annotations

import math
from typing import Sequence

import torch

from src.core.config import config


def _canonical_size(
    size: int | Sequence[int] | torch.Size | None,
) -> tuple[int, ...] | None:
    """Normalize ``size`` to a tuple so it can be prefixed to broadcasted shapes."""
    if size is None:
        return None
    if isinstance(size, torch.Size):
        return tuple(size)
    if isinstance(size, int):
        return (size,)
    return tuple(size)


def _rvs_z1(
    alpha: torch.Tensor,
    beta: torch.Tensor,
    sample_shape: tuple[int, ...],
    generator: torch.Generator | None,
) -> torch.Tensor:
    """Torch port of scipy.stats._levy_stable._rvs_Z1 (S1 parameterization, gamma=1, delta=0)."""
    device, dtype = alpha.device, alpha.dtype
    th = torch.empty(sample_shape, device=device, dtype=dtype)
    th.uniform_(-math.pi / 2.0, math.pi / 2.0, generator=generator)
    w = torch.empty(sample_shape, device=device, dtype=dtype)
    w.exponential_(1.0, generator=generator)

    a_th = alpha * th
    b_th = beta * th
    cos_th = torch.cos(th)
    tan_th = torch.tan(th)

    # alpha == 1 branch
    alpha1 = (
        2.0
        / math.pi
        * (
            (math.pi / 2.0 + b_th) * tan_th
            - beta * torch.log((math.pi / 2.0 * w * cos_th) / (math.pi / 2.0 + b_th))
        )
    )

    # alpha != 1, beta == 0 branch
    beta0 = (
        w
        / (cos_th / torch.tan(a_th) + torch.sin(th))
        * ((torch.cos(a_th) + torch.sin(a_th) * tan_th) / w) ** (1.0 / alpha)
    )

    # alpha != 1, beta != 0 branch
    val0 = beta * torch.tan(math.pi * alpha / 2.0)
    th0 = torch.atan(val0) / alpha
    val3 = w / (cos_th / torch.tan(alpha * (th0 + th)) + torch.sin(th))
    otherwise = val3 * (
        (
            torch.cos(a_th)
            + torch.sin(a_th) * tan_th
            - val0 * (torch.sin(a_th) - torch.cos(a_th) * tan_th)
        )
        / w
    ) ** (1.0 / alpha)

    non_alpha1 = torch.where(beta == 0, beta0, otherwise)
    return torch.where(alpha == 1, alpha1, non_alpha1)


def rvs(
    alpha: float | torch.Tensor,
    beta: float | torch.Tensor,
    size: int | Sequence[int] | torch.Size | None = None,
    loc: float | torch.Tensor = 0.0,
    scale: float | torch.Tensor = 1.0,
    parameterization: str = "S1",
    generator: torch.Generator | None = None,
    device: str | torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """
    Torch implementation of ``scipy.stats.levy_stable.rvs``.

    Parameters mirror SciPy: ``alpha`` in (0, 2], ``beta`` in [-1, 1],
    ``loc`` (delta) and ``scale`` (gamma) are real with scale > 0, and
    the parameterization can be ``\"S1\"`` (default, SciPy's standard) or
    ``\"S0\"`` (Zolotarev M).
    """
    device = device or config.device
    dtype = dtype or torch.float32
    size_tuple = _canonical_size(size)

    alpha_t = torch.as_tensor(alpha, dtype=dtype, device=device)
    beta_t = torch.as_tensor(beta, dtype=dtype, device=device)
    loc_t = torch.as_tensor(loc, dtype=dtype, device=device)
    scale_t = torch.as_tensor(scale, dtype=dtype, device=device)

    if torch.any((alpha_t <= 0) | (alpha_t > 2)):
        raise ValueError("alpha must be in (0, 2].")
    if torch.any((beta_t < -1) | (beta_t > 1)):
        raise ValueError("beta must be in [-1, 1].")
    if torch.any(scale_t <= 0):
        raise ValueError("scale must be positive.")

    alpha_b, beta_b, loc_b, scale_b = torch.broadcast_tensors(
        alpha_t, beta_t, loc_t, scale_t
    )
    param_shape = alpha_b.shape
    sample_shape = (
        param_shape if size_tuple is None else tuple(size_tuple) + param_shape
    )

    alpha_b = alpha_b.expand(sample_shape)
    beta_b = beta_b.expand(sample_shape)
    loc_b = loc_b.expand(sample_shape)
    scale_b = scale_b.expand(sample_shape)

    z = _rvs_z1(alpha_b, beta_b, sample_shape, generator)

    x1 = loc_b + scale_b * z
    shift = 2.0 * beta_b * scale_b * torch.log(scale_b) / math.pi
    x1 = torch.where(alpha_b == 1, x1 + shift, x1)

    param = parameterization.upper()
    if param == "S1":
        return x1
    if param == "S0":
        s0_correction = torch.where(
            alpha_b == 1, shift, scale_b * beta_b * torch.tan(math.pi * alpha_b / 2.0)
        )
        return x1 - s0_correction
    raise ValueError("parameterization must be 'S0' or 'S1'.")
