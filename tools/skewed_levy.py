from __future__ import annotations

import math
from typing import Sequence

import torch

from .levy_stable import rvs as levy_stable_rvs


def match_last_dims(data: torch.Tensor, size: Sequence[int] | torch.Size) -> torch.Tensor:
    """Broadcast a 1D tensor over the remaining dims of ``size``."""
    size = tuple(size)
    if data.dim() != 1:
        raise ValueError(f"data must be 1D, got shape {tuple(data.shape)}")
    if len(size) == 0:
        raise ValueError("size must be non-empty.")
    if data.shape[0] != size[0]:
        raise ValueError(
            f"Leading dimension mismatch: data has {data.shape[0]}, size[0] is {size[0]}"
        )
    if len(size) == 1:
        return data.contiguous()

    view_shape = (size[0],) + (1,) * (len(size) - 1)
    return data.view(*view_shape).expand(*size).contiguous()


def rvs(
    alpha: float,
    size: Sequence[int] | torch.Size,
    generator: torch.Generator | None = None,
    device: str | torch.device | None = None,
    dtype: torch.dtype | None = None,
    clamp_a: float | None = None,
) -> torch.Tensor:
    """
    Torch equivalent of ``bem.datasets.Distributions.gen_skewed_levy`` (isotropic only).
    """
    size = tuple(size)
    if len(size) == 0:
        raise ValueError("size must be non-empty.")
    batch_size = size[0]

    if device is None:
        device = torch.device("cpu")
    elif isinstance(device, str):
        device = torch.device(device)

    dtype = dtype or torch.float32
    alpha_val = float(alpha)
    if alpha_val <= 0.0 or alpha_val > 2.0:
        raise ValueError(f"alpha must be in (0, 2], got {alpha_val}.")

    if alpha_val == 2.0:
        return torch.full(size, 2.0, device=device, dtype=dtype)

    c_p = 2.0 * math.cos(math.pi * alpha_val / 4.0) ** (2.0 / alpha_val)
    a_1d = levy_stable_rvs(
        alpha=alpha_val / 2.0,
        beta=1.0,
        size=(batch_size,),
        loc=0.0,
        scale=c_p,
        generator=generator,
        device=device,
        dtype=dtype,
    )
    a = match_last_dims(a_1d, size)
    if clamp_a is not None:
        a = torch.clamp(a, 0.0, float(clamp_a))
    return a
