from typing import Tuple

import torch


def match_last_dims(data_1d: torch.Tensor, x_shape: tuple[int, ...]) -> torch.Tensor:
    """Repeat a 1D tensor so its trailing dims match a target shape."""
    assert data_1d.dim() == 1
    data = data_1d
    for _ in range(len(x_shape) - 1):
        data = data.unsqueeze(-1)
    return data.repeat(1, *x_shape[1:])


def get_timesteps(
    steps: int,
    time_spacing: str = "linear",
    device=None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    if time_spacing == "linear":
        timesteps = torch.arange(0, steps, device=device, dtype=dtype)
    elif time_spacing == "quadratic":
        timesteps = steps * (
            torch.arange(0, steps, device=device, dtype=dtype) / steps
        ) ** 2
    else:
        raise NotImplementedError(time_spacing)
    return timesteps


def gen_noise_schedule(
    alpha: float,
    diffusion_steps: int,
    time_spacing: str = "linear",
    scale: str = "scale_preserving",
    device=None,
    dtype: torch.dtype = torch.float32,
):
    if scale == "scale_preserving":
        s = 0.008
        timesteps = get_timesteps(
            diffusion_steps, time_spacing=time_spacing, device=device, dtype=dtype
        )
        schedule = torch.cos((timesteps / diffusion_steps + s) / (1 + s) * torch.pi / 2) ** 2

        baralphas = schedule / schedule[0]
        prev = torch.cat([baralphas[0:1], baralphas[:-1]])
        betas = 1 - baralphas / prev
        alphas = 1 - betas

        gammas = alphas ** (1 / alpha)
        bargammas = torch.cumprod(gammas, dim=0)

        sigmas = (1 - gammas ** alpha) ** (1 / alpha)
        barsigmas = (1 - bargammas ** alpha) ** (1 / alpha)

    elif scale == "scale_exploding":
        timesteps = get_timesteps(
            diffusion_steps, time_spacing=time_spacing, device=device, dtype=dtype
        )
        sigma_min = 0.002
        sigma_max = 80
        rho = 7

        gammas = torch.ones_like(timesteps)
        bargammas = torch.ones_like(timesteps)

        barsigmas = (
            sigma_min ** (1 / rho)
            + (timesteps / (diffusion_steps - 1))
            * (sigma_max ** (1 / rho) - sigma_min ** (1 / rho))
        ) ** rho
        barsigmas_alpha = barsigmas ** alpha
        sigmas_alpha = torch.ones_like(barsigmas) * barsigmas_alpha[0]
        for i in range(1, len(barsigmas)):
            sigmas_alpha[i] = barsigmas_alpha[i] - torch.sum(sigmas_alpha[:i])
        sigmas = sigmas_alpha ** (1 / alpha)

    else:
        raise ValueError(f"Unknown scale: {scale}")

    return gammas, bargammas, sigmas, barsigmas


class NoiseSchedule:
    def __init__(
        self,
        alpha: float,
        diffusion_steps: int,
        time_spacing: str = "linear",
        scale: str = "scale_preserving",
        device=None,
        dtype: torch.dtype = torch.float32,
    ):
        self.alpha = alpha
        self.diffusion_steps = diffusion_steps
        self.time_spacing = time_spacing
        self.scale = scale
        self.device = device
        self.dtype = dtype

        self.gammas, self.bargammas, self.sigmas, self.barsigmas = (
            x.to(device=device, dtype=dtype)
            for x in gen_noise_schedule(
                alpha=alpha,
                diffusion_steps=diffusion_steps,
                time_spacing=time_spacing,
                scale=scale,
                device=device,
                dtype=dtype,
            )
        )

        self._cached_shape: Tuple[int, ...] | None = None
        self._cached_constants: tuple[torch.Tensor, ...] | None = None

    def constants_for(
        self, x_shape: tuple[int, ...]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._cached_shape != tuple(x_shape):
            self._cached_shape = tuple(x_shape)
            g = match_last_dims(self.gammas, x_shape)
            bg = match_last_dims(self.bargammas, x_shape)
            s = match_last_dims(self.sigmas, x_shape)
            bs = match_last_dims(self.barsigmas, x_shape)
            self._cached_constants = (g, bg, s, bs)
        if self._cached_constants is None:
            raise RuntimeError("Failed to cache constants for the provided shape.")
        return self._cached_constants
