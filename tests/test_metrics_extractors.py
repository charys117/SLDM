import pytest
import torch
from metrics.extractors import get_feature_extractor


def test_identity_extractor_shape():
    x = torch.randn(4, 1, 8, 8)
    fx = get_feature_extractor("identity", device="cpu")
    feats = fx(x)
    assert feats.shape[0] == 4
    assert feats.ndim == 2


def test_inception_extractor_no_weights_smoke():
    try:
        import torchvision  # noqa: F401
    except Exception:
        pytest.skip("torchvision not available/working in this environment")

    x = torch.randn(2, 1, 32, 32).clamp(-1, 1)
    fx = get_feature_extractor("inception_v3", device="cpu", weights=None)
    feats = fx(x)
    assert feats.shape == (2, 2048)
    assert torch.isfinite(feats).all().item()
