import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from diffusion.schedule import NoiseSchedule
from training.engine import train_one_epoch
from training.objectives import make_epsilon_loss_fn


class ToyEpsModel(nn.Module):
    """
    Minimal model with DDPM-like signature: forward(x, t, y=None).
    Records the last t and y it saw so we can assert label passing.
    """
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=1)
        self.last_t = None
        self.last_y = None

    def forward(self, x, t, y=None, **kwargs):
        self.last_t = t.detach().clone()
        self.last_y = None if y is None else y.detach().clone()
        return self.conv(x)


def test_make_epsilon_loss_fn_pvn_runs_and_updates_params():
    torch.manual_seed(0)

    alpha = 1.8
    beta = 0.2
    T = 200
    sched = NoiseSchedule(alpha=alpha, diffusion_steps=T)

    # Tiny synthetic "image" dataset, like MNIST shaped data in [-1,1]
    B, C, H, W = 16, 1, 32, 32
    x = torch.randn(B, C, H, W).clamp(-1, 1)
    y = torch.randint(0, 10, (B,))

    loader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False, num_workers=0)

    model = ToyEpsModel(channels=C)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)

    loss_fn = make_epsilon_loss_fn(
        schedule=sched,
        alpha=alpha,
        beta=beta,
        noise_mode="pvn",
        lploss=2.0,
        rescale_timesteps=True,
        clamp_a=5.0,    # keep tails bounded for unit test stability
        clamp_v=5.0,
        clamp_eps=50.0,
        use_labels=False,  # ignore labels for now
    )

    w_before = model.conv.weight.detach().clone()

    avg_loss = train_one_epoch(
        model=model,
        loader=loader,
        optimizer=opt,
        loss_fn=loss_fn,
        device=torch.device("cpu"),
        grad_clip=1.0,
    )

    w_after = model.conv.weight.detach()

    assert torch.isfinite(torch.tensor(avg_loss)).item()
    assert not torch.allclose(w_before, w_after), "Expected parameters to update after training."


def test_make_epsilon_loss_fn_can_pass_labels_when_enabled():
    torch.manual_seed(0)

    alpha = 1.8
    T = 100
    sched = NoiseSchedule(alpha=alpha, diffusion_steps=T)

    B, C, H, W = 8, 1, 32, 32
    x = torch.randn(B, C, H, W).clamp(-1, 1)
    y = torch.randint(0, 10, (B,))

    loader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False, num_workers=0)

    model = ToyEpsModel(channels=C)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    loss_fn = make_epsilon_loss_fn(
        schedule=sched,
        alpha=alpha,
        beta=0.2,
        noise_mode="pvn",
        clamp_a=5.0,
        clamp_v=5.0,
        clamp_eps=50.0,
        use_labels=True,  # now we expect y to be forwarded
    )

    _ = train_one_epoch(
        model=model,
        loader=loader,
        optimizer=opt,
        loss_fn=loss_fn,
        device=torch.device("cpu"),
        grad_clip=None,
    )

    assert model.last_y is not None, "Expected labels to be passed to the model when use_labels=True."
    assert model.last_y.shape == (4,)
