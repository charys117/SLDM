import torch
from torch import nn

from training.ema import EMA
from training.checkpoint import save_checkpoint, load_checkpoint


def test_ema_update_math():
    torch.manual_seed(0)

    model = nn.Linear(4, 1, bias=False)
    with torch.no_grad():
        model.weight.zero_()

    ema = EMA(model, decay=0.5)

    # change model weights to ones, then update EMA once
    with torch.no_grad():
        model.weight.fill_(1.0)

    ema.update(model)

    # EMA: shadow = 0.5*0 + 0.5*1 = 0.5
    shadow = ema.state_dict()
    assert torch.allclose(shadow["weight"], torch.full_like(shadow["weight"], 0.5))


def test_checkpoint_saves_and_loads_ema(tmp_path):
    torch.manual_seed(0)

    model1 = nn.Linear(4, 1, bias=False)
    opt1 = torch.optim.Adam(model1.parameters(), lr=1e-3)
    ema1 = EMA(model1, decay=0.9)

    # do one update so states differ
    x = torch.randn(8, 4)
    y = torch.randn(8, 1)
    loss = ((model1(x) - y) ** 2).mean()
    loss.backward()
    opt1.step()
    ema1.update(model1)

    ckpt_path = tmp_path / "ckpt.pt"
    save_checkpoint(str(ckpt_path), model1, opt1, epoch=1, step=7, extra={"tag": "ok"}, ema=ema1)

    model2 = nn.Linear(4, 1, bias=False)
    opt2 = torch.optim.Adam(model2.parameters(), lr=1e-3)
    ema2 = EMA(model2, decay=0.9)

    ckpt = load_checkpoint(str(ckpt_path), model2, opt2, map_location="cpu", ema=ema2)

    # model params match
    for p1, p2 in zip(model1.parameters(), model2.parameters()):
        assert torch.allclose(p1, p2)

    # ema shadows match
    s1 = ema1.state_dict()
    s2 = ema2.state_dict()
    assert set(s1.keys()) == set(s2.keys())
    for k in s1:
        assert torch.allclose(s1[k], s2[k])

    assert ckpt["epoch"] == 1
    assert ckpt["step"] == 7
    assert ckpt["extra"]["tag"] == "ok"
