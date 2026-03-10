from __future__ import annotations

import math

import torch

from tools import levy_stable, pvn


class NoiseSampler:
    def sample(self, shape, *, device, dtype, generator=None) -> torch.Tensor:
        raise NotImplementedError

    def sample_like(self, x: torch.Tensor, *, generator=None) -> torch.Tensor:
        raise NotImplementedError


class GaussianNoiseSampler(NoiseSampler):
    def sample(self, shape, *, device, dtype, generator=None) -> torch.Tensor:
        return torch.randn(shape, device=device, dtype=dtype, generator=generator)

    def sample_like(self, x: torch.Tensor, *, generator=None) -> torch.Tensor:
        return torch.randn(
            x.shape,
            device=x.device,
            dtype=x.dtype,
            generator=generator,
        )


class PVNNoiseSampler(NoiseSampler):
    def __init__(
        self,
        *,
        alpha: float,
        beta: float,
        clamp_p: float | None = None,
        clamp_v: float | None = None,
        clamp_eps: float | None = None,
        mode: str = "isotropic",
    ) -> None:
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.clamp_p = clamp_p
        self.clamp_v = clamp_v
        self.clamp_eps = clamp_eps
        self.mode = mode

    def sample(self, shape, *, device, dtype, generator=None) -> torch.Tensor:
        if abs(self.alpha - 2.0) < 1e-12 and abs(self.beta) < 1e-12:
            return levy_stable.rvs(
                alpha=2.0,
                beta=0.0,
                size=shape,
                loc=0.0,
                scale=1 / math.sqrt(2),
                generator=generator,
                device=device,
                dtype=dtype,
            )
        eps = pvn.rvs(
            alpha=self.alpha,
            beta=self.beta,
            size=shape,
            generator=generator,
            device=device,
            dtype=dtype,
            clamp_p=self.clamp_p,
            clamp_v=self.clamp_v,
            mode=self.mode,
        )
        if self.clamp_eps is not None:
            eps = torch.clamp(eps, -float(self.clamp_eps), float(self.clamp_eps))
        return eps

    def sample_like(self, x: torch.Tensor, *, generator=None) -> torch.Tensor:
        return self.sample(
            x.shape, device=x.device, dtype=x.dtype, generator=generator
        )
