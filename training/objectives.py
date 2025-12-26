from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Literal, Union

import torch

from diffusion.schedule import NoiseSchedule
from diffusion.loss import epsilon_prediction_loss


def _extract_x_y(batch: Any) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    if torch.is_tensor(batch):
        return batch, None

    if isinstance(batch, (tuple, list)):
        if len(batch) == 1:
            x = batch[0]
            y = None
        elif len(batch) == 2:
            x, y = batch
        else:
            raise TypeError("Sequence batch must have length 1 or 2.")

        if not torch.is_tensor(x):
            raise TypeError("x must be a torch.Tensor.")
        if y is not None and not torch.is_tensor(y):
            raise TypeError("y must be a torch.Tensor.")
        return x, y

    if isinstance(batch, dict):
        x = None
        for key in ("x0", "x", "image", "images"):
            if key in batch:
                x = batch[key]
                break
        if x is None:
            raise TypeError("Could not extract x from batch dict.")
        if not torch.is_tensor(x):
            raise TypeError("x must be a torch.Tensor.")

        y = None
        for key in ("y", "label", "labels"):
            if key in batch:
                y = batch[key]
                break
        if y is not None and not torch.is_tensor(y):
            raise TypeError("y must be a torch.Tensor.")
        return x, y

    raise TypeError("Unsupported batch type for extracting x and y.")


def make_epsilon_loss_fn(
    schedule: NoiseSchedule,
    *,
    alpha: float,
    beta: float = 0.0,
    noise_mode: Literal["a_mixture", "pvn"] = "pvn",
    lploss: float = 2.0,
    rescale_timesteps: bool = True,
    clamp_a: Optional[float] = None,
    clamp_v: Optional[float] = None,
    clamp_eps: Optional[float] = None,
    generator: Optional[torch.Generator] = None,
    use_labels: bool = False,
) -> Callable[[torch.nn.Module, Any], torch.Tensor]:
    """
    Return a closure loss_fn(model, batch) -> scalar loss.

    - Extract x0 and optional labels from `batch`.
    - If use_labels is True and y is not None, pass model_kwargs={"y": y}.
      Otherwise pass model_kwargs=None.
    - Call diffusion.loss.epsilon_prediction_loss with the provided knobs.
    - Do not move tensors to device here; training.engine.to_device() already does that.
    """

    def loss_fn(model: torch.nn.Module, batch: Any) -> torch.Tensor:
        x0, y = _extract_x_y(batch)
        if not torch.is_floating_point(x0):
            raise TypeError("x0 must be a floating point tensor.")
        if x0.ndim < 2:
            raise ValueError(f"x0 must have at least 2 dims, got {x0.ndim}")

        if schedule.gammas.device != x0.device:
            raise ValueError(
                "NoiseSchedule tensors are on device "
                f"{schedule.gammas.device}, but x0 is on device {x0.device}. "
                "Move the schedule to the same device as x0."
            )

        model_kwargs = {"y": y} if use_labels and y is not None else None
        return epsilon_prediction_loss(
            model=model,
            x0=x0,
            schedule=schedule,
            alpha=alpha,
            beta=beta,
            noise_mode=noise_mode,
            lploss=lploss,
            rescale_timesteps=rescale_timesteps,
            clamp_a=clamp_a,
            clamp_v=clamp_v,
            clamp_eps=clamp_eps,
            generator=generator,
            model_kwargs=model_kwargs,
        )

    return loss_fn
