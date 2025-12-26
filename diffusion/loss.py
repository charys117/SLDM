from __future__ import annotations

from typing import Optional, Dict, Any, Literal, Union

import torch
import torch.nn as nn

from diffusion.schedule import NoiseSchedule
from diffusion.forward import q_sample, one_rv_loss_elements
from tools.pvn import rvs as pvn_rvs


def compute_loss_terms(x: torch.Tensor, y: torch.Tensor, lploss: float) -> torch.Tensor:
    if lploss == 2.0:
        tmp = nn.functional.mse_loss(x, y, reduction="none")
        tmp = torch.sqrt(tmp.mean(dim=list(range(1, len(x.shape)))))
        return tmp
    elif lploss == 1.0:
        tmp = nn.functional.smooth_l1_loss(x, y, beta=1, reduction="none")
        tmp = tmp.mean(dim=list(range(1, len(x.shape))))
        return tmp
    elif lploss == -1:
        return nn.functional.mse_loss(x, y, reduction="none").mean(dim=list(range(1, len(x.shape))))
    else:
        tens = x - y
        return torch.pow(
            torch.linalg.norm(tens, ord=lploss, dim=list(range(1, len(tens.shape)))),
            1.0 / lploss
        )


def _t_to_long_tensor(t: Union[int, torch.Tensor], batch_size: int, device: torch.device) -> torch.Tensor:
    """
    Ensure t is a LongTensor of shape (batch_size,) on the requested device.
    """
    if isinstance(t, int):
        t_tensor = torch.full((batch_size,), t, device=device, dtype=torch.long)
    else:
        t_tensor = t
        if not isinstance(t_tensor, torch.Tensor):
            t_tensor = torch.as_tensor(t_tensor)
        t_tensor = t_tensor.to(device=device, dtype=torch.long)

        if t_tensor.ndim == 0:
            t_tensor = t_tensor.expand(batch_size)
        elif t_tensor.shape != (batch_size,) and t_tensor.numel() == batch_size:
            t_tensor = t_tensor.reshape(batch_size)

    if t_tensor.shape != (batch_size,):
        raise ValueError(f"t must have shape ({batch_size},), got {tuple(t_tensor.shape)}")
    return t_tensor


def epsilon_prediction_loss(
    model: torch.nn.Module,
    x0: torch.Tensor,
    schedule: NoiseSchedule,
    *,
    alpha: float,
    beta: float = 0.0,
    noise_mode: Literal["a_mixture", "pvn"] = "a_mixture",
    lploss: float = 2.0,
    rescale_timesteps: bool = True,
    clamp_a: Optional[float] = None,
    clamp_v: Optional[float] = None,
    clamp_eps: Optional[float] = None,
    generator: Optional[torch.Generator] = None,
    model_kwargs: Optional[Dict[str, Any]] = None,
    t: Optional[Union[int, torch.Tensor]] = None,
    eps: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Single-sample epsilon-prediction loss (no MC replication).

    - If eps is provided, we treat it as the ground-truth noise and only compute:
        x_t = q_sample(schedule, x0, t, eps)
      (t must be provided too)
    - Else:
        If t is None: sample t ~ randint(1, T, [B])
        Then sample eps using:
          - "a_mixture": one_rv_loss_elements(alpha, schedule, x0, t, generator=..., clamp_a=...)
          - "pvn": eps = pvn_rvs(alpha, beta, size=x0.shape, generator=..., device=x0.device, dtype=x0.dtype,
                                clamp_p=clamp_a, clamp_v=clamp_v)
                  then if clamp_eps is not None: eps = eps.clamp(-clamp_eps, clamp_eps)
                  x_t = q_sample(schedule, x0, t, eps)
    - Call model(x_t, t_scaled, **model_kwargs)
      where t_scaled = t.float()/T if rescale_timesteps else t
    - Compute losses = compute_loss_terms(model_eps, eps, lploss)
    - Return losses.mean() as scalar tensor.

    Notes:
    - T = schedule.gammas.shape[0]
    - Ensure t is LongTensor on x0.device with shape (B,)
    - Keep everything differentiable
    - Do not print or log
    """
    if not torch.is_floating_point(x0):
        raise TypeError("x0 must be a floating point tensor.")
    if x0.ndim < 2:
        raise ValueError(f"x0 must have at least 2 dims, got {x0.ndim}")
    if eps is not None and t is None:
        raise ValueError("t must be provided when eps is given.")
    if noise_mode == "pvn" and not (-1.0 <= beta <= 1.0):
        raise ValueError("beta must be in [-1, 1] for PVN noise.")

    model_kwargs = {} if model_kwargs is None else model_kwargs

    batch_size = x0.shape[0]
    T = schedule.gammas.shape[0]

    if t is None:
        t_tensor = torch.randint(
            low=1,
            high=T,
            size=(batch_size,),
            generator=generator,
            device=x0.device,
        )
    else:
        t_tensor = _t_to_long_tensor(t, batch_size=batch_size, device=x0.device)

    if eps is None:
        if noise_mode == "a_mixture":
            x_t, eps, _, _ = one_rv_loss_elements(
                alpha=alpha,
                schedule=schedule,
                x0=x0,
                t=t_tensor,
                generator=generator,
                clamp_a=clamp_a,
            )
        elif noise_mode == "pvn":
            eps = pvn_rvs(
                alpha=alpha,
                beta=beta,
                size=x0.shape,
                generator=generator,
                device=x0.device,
                dtype=x0.dtype,
                clamp_p=clamp_a,
                clamp_v=clamp_v,
            )
            if clamp_eps is not None:
                eps = eps.clamp(-float(clamp_eps), float(clamp_eps))
            x_t = q_sample(schedule, x0, t_tensor, eps)
        else:
            raise ValueError(f"Unsupported noise_mode: {noise_mode}")
    else:
        if not isinstance(eps, torch.Tensor):
            raise TypeError("eps must be a torch.Tensor")
        eps = eps.to(device=x0.device, dtype=x0.dtype)
        if eps.shape != x0.shape:
            raise ValueError(f"eps must have shape {tuple(x0.shape)}, got {tuple(eps.shape)}")
        x_t = q_sample(schedule, x0, t_tensor, eps)

    t_model = t_tensor.float() / float(T) if rescale_timesteps else t_tensor
    model_eps = model(x_t, t_model, **model_kwargs)

    losses = compute_loss_terms(model_eps, eps, lploss)
    return losses.mean()
