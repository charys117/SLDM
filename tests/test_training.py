import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from training.engine import train_one_epoch, eval_one_epoch
from training.checkpoint import save_checkpoint, load_checkpoint


def test_train_one_epoch_decreases_loss():
    torch.manual_seed(0)

    # Simple linear regression problem: y = x @ w_true + noise
    N, D = 128, 8
    x = torch.randn(N, D)
    w_true = torch.randn(D, 1)
    y = x @ w_true + 0.05 * torch.randn(N, 1)

    ds = TensorDataset(x, y)
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)

    model = nn.Linear(D, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.5)

    def loss_fn(m, batch):
        xb, yb = batch
        pred = m(xb)
        return torch.mean((pred - yb) ** 2)

    device = torch.device("cpu")

    loss0 = eval_one_epoch(model, loader, loss_fn, device)
    for _ in range(5):
        _ = train_one_epoch(model, loader, opt, loss_fn, device, grad_clip=1.0)
    loss1 = eval_one_epoch(model, loader, loss_fn, device)

    assert loss1 < loss0, f"Expected loss to decrease. Got {loss0} -> {loss1}"


def test_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(0)

    D = 4
    model1 = nn.Linear(D, 1)
    opt1 = torch.optim.Adam(model1.parameters(), lr=1e-2)

    # Do one fake update so optimizer state is non-trivial
    x = torch.randn(16, D)
    y = torch.randn(16, 1)
    loss = torch.mean((model1(x) - y) ** 2)
    loss.backward()
    opt1.step()
    opt1.zero_grad(set_to_none=True)

    ckpt_path = tmp_path / "ckpt.pt"
    save_checkpoint(str(ckpt_path), model1, opt1, epoch=3, step=17, extra={"note": "hello"})

    model2 = nn.Linear(D, 1)
    opt2 = torch.optim.Adam(model2.parameters(), lr=1e-2)

    ckpt = load_checkpoint(str(ckpt_path), model2, opt2, map_location="cpu")

    # Model params must match
    for p1, p2 in zip(model1.parameters(), model2.parameters()):
        assert torch.allclose(p1, p2)

    # Metadata must match
    assert ckpt["epoch"] == 3
    assert ckpt["step"] == 17
    assert ckpt.get("extra", {}).get("note") == "hello"
