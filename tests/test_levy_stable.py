import numpy as np
import pytest
import torch
from scipy import stats
from src.tools import levy_stable

DEVICE = "cuda:0"
DTYPE = torch.float32
SEED = 117

@pytest.mark.parametrize("alpha", [1.5, 1.7, 1.8, 2.0])
@pytest.mark.parametrize("beta", [0.0, 0.3, 0.5, 0.7, 1.0])
def test_levy_stable_rvs_matches_scipy_quantiles(alpha, beta):
    """
    Generate samples with our torch implementation and SciPy and
    assert their key quantiles align within a small tolerance.
    """
    loc, scale = 0.0, 1.0
    n = 50_000

    # Torch sampling (uses Chambers-Mallows-Stuck / Nolan S1)
    torch.manual_seed(SEED)
    torch_samples = levy_stable.rvs(
        alpha,
        beta,
        size=n,
        loc=loc,
        scale=scale,
        parameterization="S1",
        device=DEVICE,
        dtype=DTYPE,
    )

    # SciPy sampling for reference distribution
    rng = np.random.default_rng(SEED)
    scipy_samples = stats.levy_stable.rvs(
        alpha, beta, loc=loc, scale=scale, size=n, random_state=rng
    )
    probs = torch.tensor([0.1, 0.5, 0.9], device=DEVICE, dtype=DTYPE)
    torch_q = torch.quantile(torch_samples, probs).cpu().numpy()
    scipy_q = np.quantile(scipy_samples, probs.cpu().numpy())

    # Allow discrepancy due to independent RNG streams and heavy tails
    tol = 0.1 * scale
    assert np.allclose(torch_q, scipy_q, atol=tol)


def _summary_stats(samples: np.ndarray, probs: tuple[float, ...] = (0.1, 0.5, 0.9)):
    q = np.quantile(samples, probs)
    return {
        "min": samples.min(),
        "max": samples.max(),
        "mean": samples.mean(),
        "std": samples.std(ddof=1),
        "skew": stats.skew(samples, bias=False),
        "quantiles": dict(zip(probs, q, strict=False)),
    }


@pytest.mark.parametrize("alpha", [0.8, 1.0, 1.5, 1.7, 1.8, 2.0])
@pytest.mark.parametrize("beta", [0.0, 0.3, 0.5, 0.7, 1.0])
def test_levy_stable_rvs_stat_summary(alpha, beta):
    loc, scale = 0.0, 1.0
    n = 500_000

    torch.manual_seed(SEED)
    torch_samples = (
        levy_stable.rvs(
            alpha,
            beta,
            size=n,
            loc=loc,
            scale=scale,
            parameterization="S1",
            device=DEVICE,
            dtype=DTYPE,
        )
        .cpu()
        .numpy()
    )

    rng = np.random.default_rng(SEED)
    scipy_samples = stats.levy_stable.rvs(
        alpha, beta, loc=loc, scale=scale, size=n, random_state=rng
    )

    torch_stats = _summary_stats(torch_samples)
    scipy_stats = _summary_stats(scipy_samples)

    ks_res = stats.ks_2samp(torch_samples, scipy_samples)
    print(f"alpha={alpha}, beta={beta}, loc={loc}, scale={scale}, n={n}, seed={SEED}")
    print(
        f"Torch stats:\nmax={torch_stats['max']:.4f}\nmin={torch_stats['min']:.4f}\nmean={torch_stats['mean']:.4f}\nstd={torch_stats['std']:.4f}\nquantile_10={torch_stats['quantiles'][0.1]:.4f}\nquantile_50={torch_stats['quantiles'][0.5]:.4f}\nquantile_90={torch_stats['quantiles'][0.9]:.4f}"
    )
    print("-------")
    print(
        f"SciPy stats:\nmax={scipy_stats['max']:.4f}\nmin={scipy_stats['min']:.4f}\nmean={scipy_stats['mean']:.4f}\nstd={scipy_stats['std']:.4f}\nquantile_10={scipy_stats['quantiles'][0.1]:.4f}\nquantile_50={scipy_stats['quantiles'][0.5]:.4f}\nquantile_90={scipy_stats['quantiles'][0.9]:.4f}"
    )
    print("-------")
    print(f"KS test: stat={ks_res.statistic:.4f}, pvalue={ks_res.pvalue:.4f}")

    assert ks_res.statistic < 0.002
    assert ks_res.pvalue > 0.5


@pytest.mark.parametrize("alpha", [0.2, 0.5, 0.7, 0.9, 0.95])
def test_positve_stable_rvs(alpha):
    loc, scale = 0.0, 1.0
    n = 500_000

    torch.manual_seed(SEED)
    torch_samples = (
        levy_stable.rvs(
            alpha,
            beta=1.0,
            size=n,
            loc=loc,
            scale=scale,
        )
    )

    assert torch_samples.min() >= 0.0


def test_levy_stable_no_nan():
    alpha, beta = 1.5, 1.0
    loc, scale = 0.0, 1.0
    n = 500_000
    seed_n = 10_000
    for seed in range(seed_n):
        gen = torch.Generator(device=DEVICE).manual_seed(seed)
        samples = levy_stable.rvs(
            alpha,
            beta,
            size=n,
            loc=loc,
            scale=scale,
            parameterization="S1",
            device=DEVICE,
            dtype=DTYPE,
            generator=gen,
    )

        assert torch.isfinite(samples).all().item()
