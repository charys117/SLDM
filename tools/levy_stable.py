from __future__ import annotations

import math
from typing import Sequence

import torch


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
    device = alpha.device
    out_dtype = alpha.dtype
    sample_dtype = torch.float32 if out_dtype == torch.float32 else out_dtype
    compute_dtype = torch.float64

    th = torch.empty(sample_shape, device=device, dtype=sample_dtype)
    th.uniform_(-math.pi / 2.0, math.pi / 2.0, generator=generator)
    w = torch.empty(sample_shape, device=device, dtype=sample_dtype)
    w.exponential_(1.0, generator=generator)

    # float32 cancellation near tan singularity can create small negative bases leading to NaNs when raising to fractional powers; compute in float64 and cast back.
    alpha_c = alpha.to(compute_dtype)
    beta_c = beta.to(compute_dtype)
    th_c = th.to(compute_dtype)
    w_c = w.to(compute_dtype)

    a_th = alpha_c * th_c
    b_th = beta_c * th_c
    cos_th = torch.cos(th_c)
    tan_th = torch.tan(th_c)

    # alpha == 1 branch
    alpha1 = (
        2.0
        / math.pi
        * (
            (math.pi / 2.0 + b_th) * tan_th
            - beta_c
            * torch.log(
                (math.pi / 2.0 * w_c * cos_th) / (math.pi / 2.0 + b_th)
            )
        )
    )

    # alpha != 1, beta == 0 branch
    beta0 = (
        w_c
        / (cos_th / torch.tan(a_th) + torch.sin(th_c))
        * ((torch.cos(a_th) + torch.sin(a_th) * tan_th) / w_c)
        ** (1.0 / alpha_c)
    )

    # alpha != 1, beta != 0 branch
    val0 = beta_c * torch.tan(math.pi * alpha_c / 2.0)
    th0 = torch.atan(val0) / alpha_c
    val3 = w_c / (cos_th / torch.tan(alpha_c * (th0 + th_c)) + torch.sin(th_c))
    otherwise = val3 * (
        (
            torch.cos(a_th)
            + torch.sin(a_th) * tan_th
            - val0 * (torch.sin(a_th) - torch.cos(a_th) * tan_th)
        )
        / w_c
    ) ** (1.0 / alpha_c)

    non_alpha1 = torch.where(beta_c == 0, beta0, otherwise)
    return torch.where(alpha_c == 1, alpha1, non_alpha1).to(out_dtype)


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
    ``\"S0\"`` (Zolotarev M). When dtype is float32, internal sampling is
    computed in float64 for numerical stability and cast back to float32.
    """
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
