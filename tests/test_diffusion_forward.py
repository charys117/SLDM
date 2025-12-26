import torch

from diffusion.schedule import NoiseSchedule
from diffusion.forward import q_sample, predict_xstart, predict_eps, one_rv_loss_elements


def test_q_sample_and_inversion_tensor_t():
    gen = torch.Generator().manual_seed(0)

    alpha = 1.8
    T = 1000
    sched = NoiseSchedule(alpha=alpha, diffusion_steps=T)

    B, C, H, W = 4, 1, 32, 32
    x0 = torch.randn(B, C, H, W, generator=gen)
    eps = torch.randn(x0.shape, generator=gen)

    # Avoid very small barsigma near t=1 to reduce numerical amplification.
    t = torch.randint(low=10, high=T, size=(B,), generator=gen)

    x_t = q_sample(sched, x0, t, eps)
    x0_hat = predict_xstart(sched, x_t, t, eps)
    eps_hat = predict_eps(sched, x_t, t, x0)

    assert x_t.shape == x0.shape
    assert torch.allclose(x0_hat, x0, atol=1e-5, rtol=1e-5)
    assert torch.allclose(eps_hat, eps, atol=1e-5, rtol=1e-5)


def test_q_sample_int_t_applies_same_t_to_whole_batch():
    gen = torch.Generator().manual_seed(0)

    alpha = 1.8
    T = 1000
    sched = NoiseSchedule(alpha=alpha, diffusion_steps=T)

    B, C, H, W = 3, 3, 32, 32
    x0 = torch.randn(B, C, H, W, generator=gen)
    eps = torch.randn(x0.shape, generator=gen)

    t_int = 50
    x_t = q_sample(sched, x0, t_int, eps)

    # Compare to explicit tensor t
    t = torch.full((B,), t_int, dtype=torch.long)
    x_t2 = q_sample(sched, x0, t, eps)

    assert torch.allclose(x_t, x_t2, atol=0.0, rtol=0.0)


def test_one_rv_loss_elements_consistency():
    gen = torch.Generator().manual_seed(0)

    alpha = 1.8
    T = 1000
    sched = NoiseSchedule(alpha=alpha, diffusion_steps=T)

    B, C, H, W = 4, 1, 32, 32
    x0 = torch.randn(B, C, H, W, generator=gen)
    t = torch.randint(low=10, high=T, size=(B,), generator=gen)

    x_t, eps, A, z = one_rv_loss_elements(
        alpha=alpha,
        schedule=sched,
        x0=x0,
        t=t,
        generator=gen,
        clamp_a=20.0,
    )

    # Shapes
    assert x_t.shape == x0.shape
    assert eps.shape == x0.shape
    assert A.shape == x0.shape
    assert z.shape == x0.shape

    # A is non-negative and clamped
    assert float(A.min().item()) >= -1e-6
    assert float(A.max().item()) <= 20.0 + 1e-6

    # eps must be sqrt(A)*z
    assert torch.allclose(eps, torch.sqrt(A) * z, atol=1e-6, rtol=1e-6)

    # Inversion must recover eps exactly (within tolerance)
    eps_hat = predict_eps(sched, x_t, t, x0)
    assert torch.allclose(eps_hat, eps, atol=1e-5, rtol=1e-5)
