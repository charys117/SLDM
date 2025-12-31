import torch
from torch import nn

from training.schedulers import WarmupStepLR


def test_warmup_steplr_values():
    model = nn.Linear(2, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)

    sched = WarmupStepLR(opt, warmup_steps=2, step_size=2, gamma=0.1)

    # Step 1: warmup -> 0.1 * (1/2) = 0.05
    sched.step(1)
    assert abs(opt.param_groups[0]["lr"] - 0.05) < 1e-12

    # Step 2: warmup -> 0.1 * (2/2) = 0.1
    sched.step(2)
    assert abs(opt.param_groups[0]["lr"] - 0.1) < 1e-12

    # Step 3: post-warmup, no decay yet -> 0.1
    sched.step(3)
    assert abs(opt.param_groups[0]["lr"] - 0.1) < 1e-12

    # Step 4: still no decay -> 0.1
    sched.step(4)
    assert abs(opt.param_groups[0]["lr"] - 0.1) < 1e-12

    # Step 5: decay triggers (after 2 post-warmup steps) -> 0.1 * 0.1 = 0.01
    sched.step(5)
    assert abs(opt.param_groups[0]["lr"] - 0.01) < 1e-12


def test_scheduler_state_dict_roundtrip():
    model = nn.Linear(2, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    sched = WarmupStepLR(opt, warmup_steps=2, step_size=2, gamma=0.1)

    sched.step(4)
    state = sched.state_dict()

    # new optimizer, restore scheduler
    model2 = nn.Linear(2, 1)
    opt2 = torch.optim.SGD(model2.parameters(), lr=0.1)
    sched2 = WarmupStepLR(opt2, warmup_steps=2, step_size=2, gamma=0.1)
    sched2.load_state_dict(state)

    assert sched2.last_step == 4
    assert abs(opt2.param_groups[0]["lr"] - 0.1) < 1e-12
