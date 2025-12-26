import torch
from tools.skewed_levy import rvs as skewed_levy_rvs


def test_skewed_levy_isotropic_shape_and_broadcast():
    g = torch.Generator().manual_seed(0)

    alpha = 1.8
    size = (4, 3, 32, 32)
    a = skewed_levy_rvs(alpha=alpha, size=size, generator=g, clamp_a=20.0)

    assert a.shape == size
    assert a.dtype == torch.float32
    assert torch.isfinite(a).all()

    # isotropic broadcast: each batch sample should be constant across C/H/W
    # check by comparing to first pixel
    ref = a[:, :, :1, :1].expand_as(a)
    assert torch.allclose(a, ref)

    assert float(a.min().item()) >= 0.0 - 1e-6
    assert float(a.max().item()) <= 20.0 + 1e-6


def test_skewed_levy_alpha2_is_constant_two():
    g = torch.Generator().manual_seed(0)
    a = skewed_levy_rvs(alpha=2.0, size=(2, 1, 8, 8), generator=g)
    assert torch.allclose(a, torch.full((2, 1, 8, 8), 2.0))
