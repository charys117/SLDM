from __future__ import annotations

from typing import Optional, Sequence, Tuple, Union

import torch

from .schedule import NoiseSchedule
from tools.skewed_levy import rvs as skewed_levy_rvs


def _t_to_batch(t: Union[int, torch.Tensor, Sequence[int]], batch_size: int, device: torch.device) -> torch.Tensor:
    """
    Convert t into a LongTensor of shape (batch_size,) on device.
    - If t is int: fill a tensor with that int.
    - If t is tensor: ensure shape (batch_size,), dtype long, on device.
    """
    if isinstance(t, int):
        return torch.full((batch_size,), t, device=device, dtype=torch.long)

    t_tensor = t
    if not isinstance(t_tensor, torch.Tensor):
        t_tensor = torch.as_tensor(t_tensor)
    t_tensor = t_tensor.to(device=device, dtype=torch.long)

    if t_tensor.ndim == 0:
        t_tensor = t_tensor.expand(batch_size)
    elif t_tensor.shape != (batch_size,) and t_tensor.numel() == batch_size:
        t_tensor = t_tensor.reshape(batch_size)

    assert t_tensor.shape == (batch_size,), f"t must have shape ({batch_size},), got {tuple(t_tensor.shape)}"
    return t_tensor


def q_sample(schedule: NoiseSchedule, x0: torch.Tensor, t: Union[int, torch.Tensor, Sequence[int]], eps: torch.Tensor) -> torch.Tensor:
    """
    Compute x_t = bg[t]*x0 + bs[t]*eps using schedule.constants_for(x0.shape).
    Requires eps.shape == x0.shape.
    t may be int or tensor.
    """
    assert torch.is_floating_point(x0), "x0 must be floating point"
    assert x0.ndim >= 2, f"x0 must have at least 2 dims, got {x0.ndim}"

    if not isinstance(eps, torch.Tensor):
        raise TypeError("eps must be a torch.Tensor")
    eps = eps.to(device=x0.device, dtype=x0.dtype)
    assert eps.shape == x0.shape, f"eps must have shape {tuple(x0.shape)}, got {tuple(eps.shape)}"

    _, bg, _, bs = schedule.constants_for(tuple(x0.shape))
    bg = bg.to(device=x0.device, dtype=x0.dtype)
    bs = bs.to(device=x0.device, dtype=x0.dtype)

    t_batch = _t_to_batch(t, x0.shape[0], x0.device)
    bg_t = bg[t_batch]
    bs_t = bs[t_batch]

    x_t = bg_t * x0 + bs_t * eps
    assert x_t.shape == x0.shape
    return x_t


def predict_xstart(schedule: NoiseSchedule, x_t: torch.Tensor, t: Union[int, torch.Tensor, Sequence[int]], eps: torch.Tensor) -> torch.Tensor:
    """
    Invert q-sample: x0 = (x_t - bs[t]*eps) / bg[t]
    """
    assert torch.is_floating_point(x_t), "x_t must be floating point"
    assert x_t.ndim >= 2, f"x_t must have at least 2 dims, got {x_t.ndim}"

    if not isinstance(eps, torch.Tensor):
        raise TypeError("eps must be a torch.Tensor")
    eps = eps.to(device=x_t.device, dtype=x_t.dtype)
    assert eps.shape == x_t.shape, f"eps must have shape {tuple(x_t.shape)}, got {tuple(eps.shape)}"

    _, bg, _, bs = schedule.constants_for(tuple(x_t.shape))
    bg = bg.to(device=x_t.device, dtype=x_t.dtype)
    bs = bs.to(device=x_t.device, dtype=x_t.dtype)

    t_batch = _t_to_batch(t, x_t.shape[0], x_t.device)
    bg_t = bg[t_batch]
    bs_t = bs[t_batch]

    x0 = (x_t - bs_t * eps) / bg_t
    assert x0.shape == x_t.shape
    return x0


def predict_eps(schedule: NoiseSchedule, x_t: torch.Tensor, t: Union[int, torch.Tensor, Sequence[int]], x0: torch.Tensor) -> torch.Tensor:
    """
    eps = (x_t - bg[t]*x0) / bs[t]
    Note: caller should avoid t==0 where bs[t]==0.
    """
    assert torch.is_floating_point(x_t), "x_t must be floating point"
    assert torch.is_floating_point(x0), "x0 must be floating point"
    assert x_t.ndim >= 2, f"x_t must have at least 2 dims, got {x_t.ndim}"
    assert x0.shape == x_t.shape, f"x0 must have shape {tuple(x_t.shape)}, got {tuple(x0.shape)}"

    x0 = x0.to(device=x_t.device, dtype=x_t.dtype)

    _, bg, _, bs = schedule.constants_for(tuple(x_t.shape))
    bg = bg.to(device=x_t.device, dtype=x_t.dtype)
    bs = bs.to(device=x_t.device, dtype=x_t.dtype)

    t_batch = _t_to_batch(t, x_t.shape[0], x_t.device)
    bg_t = bg[t_batch]
    bs_t = bs[t_batch]

    eps = (x_t - bg_t * x0) / bs_t
    assert eps.shape == x_t.shape
    return eps


def one_rv_loss_elements(
    alpha: float,
    schedule: NoiseSchedule,
    x0: torch.Tensor,
    t: Union[int, torch.Tensor, Sequence[int]],
    A: Optional[torch.Tensor] = None,
    z: Optional[torch.Tensor] = None,
    generator: Optional[torch.Generator] = None,
    clamp_a: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Proposition (9) forward noising elements:
      - If A is None: sample A via tools.skewed_levy.rvs(alpha, size=x0.shape, clamp_a=clamp_a)
      - If z is None: sample z ~ N(0, I) matching x0.shape/device/dtype (uses generator if provided)
      - eps = sqrt(A) * z
      - x_t = q_sample(schedule, x0, t, eps)
    Return (x_t, eps, A, z).
    Validate shapes/dtypes and move A/z to x0.device/dtype as needed.
    """
    assert torch.is_floating_point(x0), "x0 must be floating point"
    assert x0.ndim >= 2, f"x0 must have at least 2 dims, got {x0.ndim}"

    if A is None:
        A = skewed_levy_rvs(
            alpha=alpha,
            size=x0.shape,
            generator=generator,
            device=x0.device,
            dtype=x0.dtype,
            clamp_a=clamp_a,
        )
    else:
        if not isinstance(A, torch.Tensor):
            raise TypeError("A must be a torch.Tensor")
        assert A.shape == x0.shape, f"A must have shape {tuple(x0.shape)}, got {tuple(A.shape)}"
        if not torch.is_floating_point(A):
            raise TypeError("A must be floating point")
        A = A.to(device=x0.device, dtype=x0.dtype)

    if z is None:
        z = torch.randn(x0.shape, generator=generator, device=x0.device, dtype=x0.dtype)
    else:
        if not isinstance(z, torch.Tensor):
            raise TypeError("z must be a torch.Tensor")
        assert z.shape == x0.shape, f"z must have shape {tuple(x0.shape)}, got {tuple(z.shape)}"
        if not torch.is_floating_point(z):
            raise TypeError("z must be floating point")
        z = z.to(device=x0.device, dtype=x0.dtype)

    eps = torch.sqrt(A) * z
    x_t = q_sample(schedule, x0, t, eps)

    assert x_t.shape == x0.shape
    assert eps.shape == x0.shape
    return x_t, eps, A, z
