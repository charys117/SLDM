import torch
import torch.nn as nn

from diffusion.schedule import NoiseSchedule
from diffusion.loss import compute_loss_terms, epsilon_prediction_loss


def test_compute_loss_terms_l2_rmse():
    # x=0, y=1 => mse=1 everywhere, mean dims=1, sqrt=1
    x = torch.zeros(2, 1, 2, 2)
    y = torch.ones(2, 1, 2, 2)
    out = compute_loss_terms(x, y, lploss=2.0)
    assert out.shape == (2,)
    assert torch.allclose(out, torch.ones(2))


def test_epsilon_prediction_loss_fixed_eps_and_t_matches_expected_and_scales_t():
    torch.manual_seed(0)

    alpha = 1.8
    T = 1000
    sched = NoiseSchedule(alpha=alpha, diffusion_steps=T)

    B, C, H, W = 4, 1, 32, 32
    x0 = torch.randn(B, C, H, W)

    t = torch.full((B,), 50, dtype=torch.long)
    eps = torch.randn_like(x0)

    class RecordTConstantModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.tensor(0.0))
            self.last_t = None

        def forward(self, x, t_in, **kwargs):
            self.last_t = t_in.detach().clone()
            return self.w * torch.ones_like(x)

    model = RecordTConstantModel()

    loss = epsilon_prediction_loss(
        model=model,
        x0=x0,
        schedule=sched,
        alpha=alpha,
        beta=0.2,
        noise_mode="pvn",   # irrelevant because eps is provided
        lploss=2.0,
        rescale_timesteps=True,
        t=t,
        eps=eps,
    )

    # timestep scaling check
    expected_t = t.float() * (1.0 / T)
    assert model.last_t is not None
    assert torch.allclose(model.last_t.cpu(), expected_t)

    # expected loss: model_eps = 0 (w=0) => loss = mean(RMSE(0, eps))
    expected = compute_loss_terms(torch.zeros_like(eps), eps, lploss=2.0).mean()
    assert torch.allclose(loss, expected, atol=1e-6, rtol=1e-6)

    loss.backward()
    assert model.w.grad is not None
    assert torch.isfinite(model.w.grad).all().item()
    assert abs(float(model.w.grad.item())) > 0.0


def test_epsilon_prediction_loss_a_mixture_smoke_backward():
    torch.manual_seed(0)

    alpha = 1.8
    T = 200  # smaller for test speed
    sched = NoiseSchedule(alpha=alpha, diffusion_steps=T)

    B, C, H, W = 2, 1, 32, 32
    x0 = torch.randn(B, C, H, W)

    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(C, C, kernel_size=1)

        def forward(self, x, t_in, **kwargs):
            return self.conv(x)

    model = TinyModel()

    loss = epsilon_prediction_loss(
        model=model,
        x0=x0,
        schedule=sched,
        alpha=alpha,
        noise_mode="a_mixture",
        lploss=2.0,
        rescale_timesteps=True,
        clamp_a=5.0,   # keep A bounded
    )

    assert loss.ndim == 0
    assert torch.isfinite(loss).item()

    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all().item() for g in grads)


def test_epsilon_prediction_loss_pvn_smoke_backward():
    torch.manual_seed(0)

    alpha = 1.8
    T = 200
    sched = NoiseSchedule(alpha=alpha, diffusion_steps=T)

    B, C, H, W = 2, 1, 32, 32
    x0 = torch.randn(B, C, H, W)

    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(C, C, kernel_size=1)

        def forward(self, x, t_in, **kwargs):
            return self.conv(x)

    model = TinyModel()

    loss = epsilon_prediction_loss(
        model=model,
        x0=x0,
        schedule=sched,
        alpha=alpha,
        beta=0.2,
        noise_mode="pvn",
        lploss=2.0,
        rescale_timesteps=True,
        clamp_a=5.0,     # used as clamp_p for PVN
        clamp_v=5.0,
        clamp_eps=50.0,  # clamp final eps to avoid extreme tails in unit tests
    )

    assert loss.ndim == 0
    assert torch.isfinite(loss).item()

    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all().item() for g in grads)
