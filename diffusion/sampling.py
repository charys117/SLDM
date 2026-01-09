from __future__ import annotations

import math
from typing import Dict, Generator

import torch

from .forward import predict_eps, predict_xstart
from .schedule import NoiseSchedule
from .utils import scale_timesteps
from tools.levy_stable import rvs as levy_stable_rvs


def pvn_coeffs(alpha: float, beta: float) -> tuple[float, float, float]:
    abs_beta = abs(beta)
    eta = (1.0 - abs_beta) ** (1.0 / alpha)
    theta = math.copysign(abs_beta ** (1.0 / alpha), beta)
    c_p = 2.0 * math.cos(math.pi * alpha / 4.0) ** (2.0 / alpha)
    return eta, theta, c_p


class PVNSampler:
    def __init__(
        self,
        schedule: NoiseSchedule,
        *,
        alpha: float,
        beta: float,
        rescale_timesteps: bool = True,
        clamp_p: float | None = None,
        clamp_v: float | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        self.schedule = schedule
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.rescale_timesteps = rescale_timesteps
        self.clamp_p = clamp_p
        self.clamp_v = clamp_v

        if device is None:
            device = schedule.gammas.device
        self.device = torch.device(device)

        if dtype is None:
            dtype = schedule.gammas.dtype
        self.dtype = dtype

        self._eta, self._theta, self._c_p = pvn_coeffs(self.alpha, self.beta)

        self.P_seq: torch.Tensor | None = None
        self.V_seq: torch.Tensor | None = None
        self.Sigma_seq: torch.Tensor | None = None
        self.Shift_seq: torch.Tensor | None = None
        self._prepared_shape: tuple[int, ...] | None = None

    def _scale_timesteps(self, t: torch.Tensor) -> torch.Tensor:
        if self.rescale_timesteps:
            T = self.schedule.gammas.shape[0]
            return t.float() / float(T)
        return t

    def prepare(
        self,
        shape: tuple[int, ...],
        *,
        generator: torch.Generator | None = None,
    ) -> None:
        shape = tuple(shape)
        if len(shape) < 2:
            raise ValueError(f"shape must have at least 2 dims, got {shape}")

        B = shape[0]
        T = int(self.schedule.gammas.shape[0])
        device = self.device
        dtype = self.dtype

        eta_t = torch.as_tensor(self._eta, device=device, dtype=dtype)
        theta_t = torch.as_tensor(self._theta, device=device, dtype=dtype)

        P_seq_1d = levy_stable_rvs(
            alpha=self.alpha / 2.0,
            beta=1.0,
            loc=0.0,
            scale=self._c_p,
            size=(T, B),
            generator=generator,
            device=device,
            dtype=dtype,
        )
        P_seq_1d = torch.clamp(P_seq_1d, min=0.0)
        if self.clamp_p is not None:
            P_seq_1d = torch.clamp(P_seq_1d, 0.0, float(self.clamp_p))

        V_seq_1d = levy_stable_rvs(
            alpha=self.alpha,
            beta=1.0,
            loc=0.0,
            scale=1.0,
            size=(T, B),
            generator=generator,
            device=device,
            dtype=dtype,
        )
        if self.clamp_v is not None:
            V_seq_1d = torch.clamp(V_seq_1d, -float(self.clamp_v), float(self.clamp_v))

        g = self.schedule.gammas.to(device=device, dtype=dtype)
        s = self.schedule.sigmas.to(device=device, dtype=dtype)

        Sigma_seq = torch.empty((T, B), device=device, dtype=dtype)
        Shift_seq = torch.empty((T, B), device=device, dtype=dtype)

        Sigma_seq[0] = (s[0] * eta_t) ** 2 * P_seq_1d[0]
        Shift_seq[0] = s[0] * theta_t * V_seq_1d[0]
        for t in range(1, T):
            Sigma_seq[t] = (s[t] * eta_t) ** 2 * P_seq_1d[t] + (g[t] ** 2) * Sigma_seq[t - 1]
            Shift_seq[t] = s[t] * theta_t * V_seq_1d[t] + g[t] * Shift_seq[t - 1]

        self.P_seq = P_seq_1d
        self.V_seq = V_seq_1d
        self.Sigma_seq = Sigma_seq
        self.Shift_seq = Shift_seq
        self._prepared_shape = shape

    def p_mean_variance(
        self,
        model: torch.nn.Module,
        x: torch.Tensor,
        t: torch.Tensor,
        *,
        clip_denoised: bool = False,
        denoised_fn=None,
        model_kwargs: dict | None = None,
    ) -> dict:
        if self.Sigma_seq is None or self.Shift_seq is None:
            raise RuntimeError("prepare() must be called before p_mean_variance().")

        model_kwargs = {} if model_kwargs is None else model_kwargs
        t = t.to(device=x.device, dtype=torch.long)

        eps_hat = model(x, self._scale_timesteps(t), **model_kwargs)
        x0_hat = predict_xstart(self.schedule, x, t, eps_hat)

        used_denoiser = False
        if denoised_fn is not None:
            x0_hat = denoised_fn(x0_hat)
            used_denoiser = True
        if clip_denoised:
            x0_hat = x0_hat.clamp(-1.0, 1.0)
            used_denoiser = True
        if used_denoiser:
            eps_hat = predict_eps(self.schedule, x, t, x0_hat)

        B = x.shape[0]
        idx = torch.arange(B, device=x.device)

        Sigma_seq = self.Sigma_seq.to(device=x.device, dtype=x.dtype)
        Shift_seq = self.Shift_seq.to(device=x.device, dtype=x.dtype)

        Sigma_t = Sigma_seq[t, idx]
        Sigma_prev = Sigma_seq[t - 1, idx]
        Shift_t = Shift_seq[t, idx]
        Shift_prev = Shift_seq[t - 1, idx]

        g = self.schedule.gammas.to(device=x.device, dtype=x.dtype)
        bg = self.schedule.bargammas.to(device=x.device, dtype=x.dtype)
        g_t = g[t]
        bg_t = bg[t]
        bg_prev = bg[t - 1]

        denom = Sigma_t + 1e-12
        K = g_t * Sigma_prev / denom
        Gamma = 1.0 - (g_t ** 2 * Sigma_prev) / denom
        var = torch.clamp(Gamma * Sigma_prev, min=0.0)

        def bcast(v: torch.Tensor) -> torch.Tensor:
            return v.view(B, *([1] * (x.ndim - 1)))

        mu_prev = bcast(bg_prev) * x0_hat + bcast(Shift_prev)
        mu_t = bcast(bg_t) * x0_hat + bcast(Shift_t)
        mean = mu_prev + bcast(K) * (x - mu_t)

        return {"eps": eps_hat, "x0": x0_hat, "mean": mean, "variance": bcast(var)}

    def p_sample(
        self,
        model: torch.nn.Module,
        x: torch.Tensor,
        t: torch.Tensor,
        *,
        clip_denoised: bool = False,
        denoised_fn=None,
        model_kwargs: dict | None = None,
        generator: torch.Generator | None = None,
    ) -> dict:
        t = t.to(device=x.device, dtype=torch.long)
        out = self.p_mean_variance(
            model,
            x,
            t,
            clip_denoised=clip_denoised,
            denoised_fn=denoised_fn,
            model_kwargs=model_kwargs,
        )
        noise = torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)
        B = x.shape[0]
        nonzero_mask = (t != 1).float().view(B, *([1] * (x.ndim - 1)))
        sample = out["mean"] + nonzero_mask * torch.sqrt(out["variance"]) * noise
        return {"sample": sample, **out}

    def p_sample_loop_progressive(
        self,
        model: torch.nn.Module,
        shape: tuple[int, ...],
        *,
        noise: torch.Tensor | None = None,
        clip_denoised: bool = False,
        denoised_fn=None,
        model_kwargs: dict | None = None,
        generator: torch.Generator | None = None,
        get_sample_history: bool = False,
    ) -> Generator[Dict[str, torch.Tensor], None, None]:
        shape = tuple(shape)
        if len(shape) < 2:
            raise ValueError(f"shape must have at least 2 dims, got {shape}")

        B = shape[0]
        T = int(self.schedule.gammas.shape[0])

        if (
            self.P_seq is None
            or self.V_seq is None
            or self.Sigma_seq is None
            or self.Shift_seq is None
            or self._prepared_shape is None
            or self._prepared_shape[0] != B
        ):
            self.prepare(shape, generator=generator)

        model_kwargs = {} if model_kwargs is None else model_kwargs
        device = self.device
        dtype = self.dtype

        if noise is not None:
            img = noise
        else:
            z0 = torch.randn(shape, device=device, dtype=dtype, generator=generator)
            Shift_T = self.Shift_seq[-1].view(B, *([1] * (len(shape) - 1))).expand(shape)
            Sig_T = self.Sigma_seq[-1].view(B, *([1] * (len(shape) - 1))).expand(shape)
            img = Shift_T + torch.sqrt(Sig_T) * z0

        yield {"sample": img}
        for i in range(T - 1, 0, -1):
            t = torch.full((B,), i, dtype=torch.long, device=device)
            out = self.p_sample(
                model,
                img,
                t,
                clip_denoised=clip_denoised,
                denoised_fn=denoised_fn,
                model_kwargs=model_kwargs,
                generator=generator,
            )
            yield out
            img = out["sample"]

    def p_sample_loop(
        self,
        model: torch.nn.Module,
        shape: tuple[int, ...],
        *,
        noise: torch.Tensor | None = None,
        clip_denoised: bool = False,
        denoised_fn=None,
        model_kwargs: dict | None = None,
        generator: torch.Generator | None = None,
        get_sample_history: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        final = None
        history = [] if get_sample_history else None
        for out in self.p_sample_loop_progressive(
            model,
            shape,
            noise=noise,
            clip_denoised=clip_denoised,
            denoised_fn=denoised_fn,
            model_kwargs=model_kwargs,
            generator=generator,
            get_sample_history=get_sample_history,
        ):
            final = out["sample"]
            if history is not None:
                history.append(final)

        if final is None:
            raise RuntimeError("Sampling loop produced no outputs.")

        if history is not None:
            return final, torch.stack(history, dim=0)
        return final


class GaussianSampler:
    def __init__(
        self,
        schedule: NoiseSchedule,
        *,
        rescale_timesteps: bool = True,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        self.schedule = schedule
        self.rescale_timesteps = rescale_timesteps

        if device is None:
            device = schedule.gammas.device
        self.device = torch.device(device)

        if dtype is None:
            dtype = schedule.gammas.dtype
        self.dtype = dtype

    def _scale_timesteps(self, t: torch.Tensor) -> torch.Tensor:
        T = self.schedule.gammas.shape[0]
        return scale_timesteps(t, T, self.rescale_timesteps)

    def p_mean_variance(
        self,
        model: torch.nn.Module,
        x: torch.Tensor,
        t: torch.Tensor,
        *,
        clip_denoised: bool = False,
        denoised_fn=None,
        model_kwargs: dict | None = None,
    ) -> dict:
        model_kwargs = {} if model_kwargs is None else model_kwargs
        t = t.to(device=x.device, dtype=torch.long)

        eps_hat = model(x, self._scale_timesteps(t), **model_kwargs)
        x0_hat = predict_xstart(self.schedule, x, t, eps_hat)

        used_denoiser = False
        if denoised_fn is not None:
            x0_hat = denoised_fn(x0_hat)
            used_denoiser = True
        if clip_denoised:
            x0_hat = x0_hat.clamp(-1.0, 1.0)
            used_denoiser = True
        if used_denoiser:
            eps_hat = predict_eps(self.schedule, x, t, x0_hat)

        g, bg, s, bs = self.schedule.constants_for(tuple(x.shape))
        g = g.to(device=x.device, dtype=x.dtype)
        bg = bg.to(device=x.device, dtype=x.dtype)
        s = s.to(device=x.device, dtype=x.dtype)
        bs = bs.to(device=x.device, dtype=x.dtype)

        t_prev = torch.clamp(t - 1, min=0)
        g_t = g[t]
        s_t = s[t]
        bs_t = bs[t]
        bg_prev = bg[t_prev]
        bs_prev = bs[t_prev]

        bs_t_sq = bs_t ** 2
        bs_prev_sq = bs_prev ** 2
        s_t_sq = s_t ** 2
        denom = bs_t_sq + 1e-12

        coef_x0 = bg_prev * s_t_sq / denom
        coef_xt = g_t * bs_prev_sq / denom
        mean = coef_x0 * x0_hat + coef_xt * x

        var = s_t_sq * bs_prev_sq / denom
        return {"eps": eps_hat, "x0": x0_hat, "mean": mean, "variance": var}

    def p_sample(
        self,
        model: torch.nn.Module,
        x: torch.Tensor,
        t: torch.Tensor,
        *,
        clip_denoised: bool = False,
        denoised_fn=None,
        model_kwargs: dict | None = None,
        generator: torch.Generator | None = None,
    ) -> dict:
        t = t.to(device=x.device, dtype=torch.long)
        out = self.p_mean_variance(
            model,
            x,
            t,
            clip_denoised=clip_denoised,
            denoised_fn=denoised_fn,
            model_kwargs=model_kwargs,
        )
        noise = torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)
        B = x.shape[0]
        nonzero_mask = (t != 1).float().view(B, *([1] * (x.ndim - 1)))
        sample = out["mean"] + nonzero_mask * torch.sqrt(out["variance"]) * noise
        return {"sample": sample, **out}

    def p_sample_loop_progressive(
        self,
        model: torch.nn.Module,
        shape: tuple[int, ...],
        *,
        noise: torch.Tensor | None = None,
        clip_denoised: bool = False,
        denoised_fn=None,
        model_kwargs: dict | None = None,
        generator: torch.Generator | None = None,
        get_sample_history: bool = False,
    ) -> Generator[Dict[str, torch.Tensor], None, None]:
        shape = tuple(shape)
        if len(shape) < 2:
            raise ValueError(f"shape must have at least 2 dims, got {shape}")

        B = shape[0]
        T = int(self.schedule.gammas.shape[0])

        model_kwargs = {} if model_kwargs is None else model_kwargs
        device = self.device
        dtype = self.dtype

        if noise is not None:
            img = noise
        else:
            z0 = torch.randn(shape, device=device, dtype=dtype, generator=generator)
            bs_T = self.schedule.barsigmas[-1].to(device=device, dtype=dtype)
            img = bs_T * z0

        yield {"sample": img}
        for i in range(T - 1, 0, -1):
            t = torch.full((B,), i, dtype=torch.long, device=device)
            out = self.p_sample(
                model,
                img,
                t,
                clip_denoised=clip_denoised,
                denoised_fn=denoised_fn,
                model_kwargs=model_kwargs,
                generator=generator,
            )
            yield out
            img = out["sample"]

    def p_sample_loop(
        self,
        model: torch.nn.Module,
        shape: tuple[int, ...],
        *,
        noise: torch.Tensor | None = None,
        clip_denoised: bool = False,
        denoised_fn=None,
        model_kwargs: dict | None = None,
        generator: torch.Generator | None = None,
        get_sample_history: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        final = None
        history = [] if get_sample_history else None
        for out in self.p_sample_loop_progressive(
            model,
            shape,
            noise=noise,
            clip_denoised=clip_denoised,
            denoised_fn=denoised_fn,
            model_kwargs=model_kwargs,
            generator=generator,
            get_sample_history=get_sample_history,
        ):
            final = out["sample"]
            if history is not None:
                history.append(final)

        if final is None:
            raise RuntimeError("Sampling loop produced no outputs.")

        if history is not None:
            return final, torch.stack(history, dim=0)
        return final
