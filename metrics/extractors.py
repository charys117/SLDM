import torch

from .inception import InceptionV3FeatureExtractor


def get_feature_extractor(
    name: str,
    *,
    device: str | torch.device,
    dtype: torch.dtype = torch.float32,
    weights: str | None = "DEFAULT",
):
    if name == "identity":
        def _identity(images: torch.Tensor) -> torch.Tensor:
            return images.to(device=device, dtype=dtype).flatten(1)

        return _identity
    if name == "inception_v3":
        return InceptionV3FeatureExtractor(
            device=device,
            dtype=dtype,
            weights=weights,
        )
    raise ValueError(f"Unknown feature extractor: {name!r}")
