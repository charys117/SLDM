import torch
import torch.nn as nn

from diffusion.schedule import NoiseSchedule
from diffusion.sampling import PVNSampler


class ZeroEpsModel(nn.Module):
    """Model that always predicts eps=0, with DDPM-like signature."""
    def forward(self, x, t, y=None, **kwargs):
        return torch.zeros_like(x)


def test_pvn_sampler_shapes_and_finiteness():
    alpha = 1.8
    beta = 0.2
    T = 30
    sched = NoiseSchedule(alpha=alpha, diffusion_steps=T)

    sampler = PVNSampler(
        sched,
        alpha=alpha,
        beta=beta,
        rescale_timesteps=True,
        clamp_p=5.0,
        clamp_v=5.0,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )

    model = ZeroEpsModel()

    g = torch.Generator().manual_seed(0)
    B, C, H, W = 2, 1, 8, 8
    out = sampler.p_sample_loop(
        model,
        shape=(B, C, H, W),
        noise=None,
        clip_denoised=True,  # keeps things stable even with zero-eps model
        generator=g,
        get_sample_history=False,
    )

    assert isinstance(out, torch.Tensor)
    assert out.shape == (B, C, H, W)
    assert torch.isfinite(out).all().item()


def test_pvn_sampler_deterministic_with_generator_seed():
    alpha = 1.8
    beta = 0.2
    T = 20
    sched = NoiseSchedule(alpha=alpha, diffusion_steps=T)

    model = ZeroEpsModel()

    def run_once(seed: int):
        sampler = PVNSampler(
            sched,
            alpha=alpha,
            beta=beta,
            rescale_timesteps=True,
            clamp_p=5.0,
            clamp_v=5.0,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        gen = torch.Generator().manual_seed(seed)
        return sampler.p_sample_loop(
            model,
            shape=(2, 1, 8, 8),
            clip_denoised=True,
            generator=gen,
        )

    a = run_once(123)
    b = run_once(123)
    c = run_once(456)

    assert torch.allclose(a, b)
    assert not torch.allclose(a, c)


def test_beta_zero_produces_zero_shift_sequence():
    alpha = 1.8
    beta = 0.0
    T = 20
    sched = NoiseSchedule(alpha=alpha, diffusion_steps=T)

    sampler = PVNSampler(
        sched,
        alpha=alpha,
        beta=beta,
        rescale_timesteps=True,
        clamp_p=5.0,
        clamp_v=5.0,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )

    gen = torch.Generator().manual_seed(0)
    sampler.prepare(shape=(3, 1, 8, 8), generator=gen)

    # theta(beta=0)=0 => all shifts should be exactly 0
    assert torch.allclose(sampler.Shift_seq, torch.zeros_like(sampler.Shift_seq))
    # Sigma should still be non-negative
    assert (sampler.Sigma_seq >= 0).all().item()
