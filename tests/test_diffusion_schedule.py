import torch
from diffusion.schedule import gen_noise_schedule, NoiseSchedule


def test_gen_noise_schedule_scale_preserving_invariants():
    alpha = 1.8
    T = 1000
    g, bg, s, bs = gen_noise_schedule(alpha=alpha, diffusion_steps=T, scale="scale_preserving")

    assert g.shape == (T,)
    assert bg.shape == (T,)
    assert s.shape == (T,)
    assert bs.shape == (T,)

    assert torch.isfinite(g).all()
    assert torch.isfinite(bg).all()
    assert torch.isfinite(s).all()
    assert torch.isfinite(bs).all()

    # DLPM schedule properties at t=0
    assert abs(float(g[0].item()) - 1.0) < 1e-6
    assert abs(float(bg[0].item()) - 1.0) < 1e-6
    assert abs(float(bs[0].item()) - 0.0) < 1e-6

    # bargammas and barsigmas should be within [0,1] (allow tiny numerical slack)
    assert float(bg.min().item()) >= -1e-6
    assert float(bg.max().item()) <= 1.0 + 1e-6
    assert float(bs.min().item()) >= -1e-6
    assert float(bs.max().item()) <= 1.0 + 1e-4


def test_noise_schedule_broadcast_and_cache():
    alpha = 1.8
    T = 1000
    sched = NoiseSchedule(alpha=alpha, diffusion_steps=T)

    x_shape = (4, 1, 32, 32)
    g1, bg1, s1, bs1 = sched.constants_for(x_shape)

    assert g1.shape == (T, 1, 32, 32)
    assert bg1.shape == (T, 1, 32, 32)
    assert s1.shape == (T, 1, 32, 32)
    assert bs1.shape == (T, 1, 32, 32)

    # broadcast sanity: all pixels equal for a fixed t
    assert torch.allclose(bs1[10], bs1[10, :, :1, :1].expand_as(bs1[10]))

    # cached objects reused for same shape
    g2, bg2, s2, bs2 = sched.constants_for(x_shape)
    assert g1 is g2
    assert bg1 is bg2
    assert s1 is s2
    assert bs1 is bs2

    # different shape triggers re-broadcast
    x_shape2 = (2, 3, 32, 32)
    g3, bg3, s3, bs3 = sched.constants_for(x_shape2)
    assert g3.shape == (T, 3, 32, 32)
    assert bs3.shape == (T, 3, 32, 32)
