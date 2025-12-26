import torch


class RunningFeatureStats:
    def __init__(
        self,
        dim: int,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float64,
    ) -> None:
        self.dim = dim
        self.device = device
        self.dtype = dtype
        self.n: int = 0
        self.sum = torch.zeros(self.dim, device=self.device, dtype=self.dtype)
        self.sum_sq = torch.zeros(self.dim, self.dim, device=self.device, dtype=self.dtype)

    def update(self, feats: torch.Tensor) -> None:
        feats = feats.to(device=self.device, dtype=self.dtype)
        self.n += feats.shape[0]
        self.sum += feats.sum(dim=0)
        self.sum_sq += feats.T @ feats

    def finalize(self) -> tuple[torch.Tensor, torch.Tensor]:
        mean = self.sum / self.n
        cov = (self.sum_sq - self.n * mean[:, None] @ mean[None, :]) / max(self.n - 1, 1)
        cov = 0.5 * (cov + cov.T)
        return mean, cov


def _sqrtm_psd(mat: torch.Tensor, eps: float = 1e-10) -> torch.Tensor:
    mat = 0.5 * (mat + mat.T)
    vals, vecs = torch.linalg.eigh(mat)
    vals = torch.clamp(vals, min=0)
    sqrt_vals = torch.sqrt(vals + eps)
    sqrtm = (vecs * sqrt_vals.unsqueeze(0)) @ vecs.T
    sqrtm = 0.5 * (sqrtm + sqrtm.T)
    return sqrtm


def frechet_distance(
    mu1: torch.Tensor,
    cov1: torch.Tensor,
    mu2: torch.Tensor,
    cov2: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    mu1 = mu1.to(dtype=torch.float64)
    mu2 = mu2.to(dtype=torch.float64)
    cov1 = cov1.to(dtype=torch.float64)
    cov2 = cov2.to(dtype=torch.float64)

    eye = torch.eye(cov1.shape[0], device=cov1.device, dtype=cov1.dtype)
    cov1 = cov1 + eps * eye
    cov2 = cov2 + eps * eye

    diff = mu1 - mu2
    cov1_sqrt = _sqrtm_psd(cov1)
    middle = cov1_sqrt @ cov2 @ cov1_sqrt
    middle = 0.5 * (middle + middle.T)
    middle_sqrt = _sqrtm_psd(middle)

    fid = diff.dot(diff) + torch.trace(cov1) + torch.trace(cov2) - 2 * torch.trace(middle_sqrt)
    fid = torch.clamp(fid, min=0)
    return fid
