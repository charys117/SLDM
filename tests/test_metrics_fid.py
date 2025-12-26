import torch
from metrics.fid import RunningFeatureStats, frechet_distance


def test_running_stats_matches_direct_unbiased():
    g = torch.Generator().manual_seed(0)
    N, D = 50, 8
    x = torch.randn(N, D, generator=g)

    rs = RunningFeatureStats(dim=D)
    rs.update(x[:20])
    rs.update(x[20:])
    mu, cov = rs.finalize()

    x64 = x.to(torch.float64)
    mu2 = x64.mean(0)
    # unbiased cov: (X^T X - n mu mu^T)/(n-1)
    cov2 = (x64.T @ x64) - N * (mu2[:, None] @ mu2[None, :])
    cov2 = cov2 / (N - 1)
    cov2 = 0.5 * (cov2 + cov2.T)

    assert torch.allclose(mu, mu2, atol=1e-10, rtol=1e-10)
    assert torch.allclose(cov, cov2, atol=1e-10, rtol=1e-10)


def test_fid_zero_when_same():
    g = torch.Generator().manual_seed(0)
    N, D = 100, 8
    x = torch.randn(N, D, generator=g)

    rs = RunningFeatureStats(dim=D); rs.update(x)
    mu, cov = rs.finalize()

    fid = frechet_distance(mu, cov, mu, cov)
    assert float(fid.item()) >= 0.0
    assert abs(float(fid.item())) < 1e-8


def test_fid_symmetric():
    g = torch.Generator().manual_seed(0)
    N, D = 80, 8
    x = torch.randn(N, D, generator=g)
    y = torch.randn(N, D, generator=g) + 0.5

    rsx = RunningFeatureStats(dim=D); rsx.update(x)
    rsy = RunningFeatureStats(dim=D); rsy.update(y)
    mux, covx = rsx.finalize()
    muy, covy = rsy.finalize()

    fxy = frechet_distance(mux, covx, muy, covy).item()
    fyx = frechet_distance(muy, covy, mux, covx).item()

    assert abs(fxy - fyx) < 1e-8
    assert fxy >= -1e-8
