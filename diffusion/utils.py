from __future__ import annotations

import torch


def scale_timesteps(
    t: torch.Tensor,
    num_timesteps: int,
    rescale_timesteps: bool,
) -> torch.Tensor:
    """
    Match improved-diffusion timestep scaling.

    When rescale_timesteps is True, scale integer timesteps to the [0, 1000]
    range used by OpenAI's improved-diffusion models.
    """
    if not rescale_timesteps:
        return t
    return t.float() * (1000.0 / float(num_timesteps))

