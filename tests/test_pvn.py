import pytest
import torch
from scipy import stats

from src.tools import levy_stable, pvn

DEVICE = torch.device("cuda:0")
DTYPE = torch.float32
SEED = 117
N = 500_000


@pytest.mark.parametrize("alpha", [1.2, 1.5, 1.8, 1.9])
@pytest.mark.parametrize("beta", [0.0, 0.3, 0.5, 0.7, 1.0])
def test_pvn_matches_levy_stable_quantiles(alpha: float, beta: float) -> None:
    """PVN sampler should match the base stable sampler in marginal distribution."""
    torch.manual_seed(SEED)
    pvn_samples = pvn.rvs(alpha, beta, size=(N,), device=DEVICE, dtype=DTYPE)

    torch.manual_seed(SEED)
    base_samples = levy_stable.rvs(
        alpha,
        beta,
        size=(N,),
        loc=0.0,
        scale=1.0,
        parameterization="S1",
        device=DEVICE,
        dtype=DTYPE,
    )

    probs = torch.tensor([0.1, 0.5, 0.9], device=DEVICE, dtype=DTYPE)
    pvn_q = torch.quantile(pvn_samples, probs)
    base_q = torch.quantile(base_samples, probs)

    # Allow higher tolerance for heavier-tailed cases (alpha < 1).
    quantile_tol = 0.1
    assert torch.allclose(pvn_q, base_q, atol=quantile_tol)

    ks_res = stats.ks_2samp(pvn_samples.cpu().numpy(), base_samples.cpu().numpy())

    assert ks_res.statistic < 0.002


def test_pvn_no_nan():
    alpha, beta = 1.5, 1.0
    n = 500_000
    seed_n = 10_000
    for seed in range(seed_n):
        gen = torch.Generator(device=DEVICE).manual_seed(seed)
        samples = pvn.rvs(
            alpha,
            beta,   
            size=(n,),
            device=DEVICE,
            dtype=DTYPE,
            generator=gen,
    )

        assert torch.isfinite(samples).all().item()