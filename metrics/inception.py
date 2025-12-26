import torch
import torch.nn.functional as F


class InceptionV3FeatureExtractor:
    def __init__(
        self,
        *,
        device: str | torch.device,
        dtype: torch.dtype = torch.float32,
        weights: str | None = "DEFAULT",
        resize: int = 299,
    ) -> None:
        import torchvision

        self.device = torch.device(device)
        self.dtype = dtype
        self.resize = resize

        if weights == "DEFAULT":
            weights_obj = torchvision.models.Inception_V3_Weights.DEFAULT
        elif weights is None:
            weights_obj = None
        else:
            try:
                weights_obj = torchvision.models.Inception_V3_Weights[weights]
            except KeyError as exc:
                raise ValueError(f"Unknown inception_v3 weights: {weights!r}") from exc

        aux_logits = weights_obj is not None  # torchvision requires aux_logits=True for pretrained weights.
        self.model = torchvision.models.inception_v3(
            aux_logits=aux_logits,
            weights=weights_obj,
        )
        self.model.to(self.device)
        self.model.eval()
        self.model.requires_grad_(False)

        self._features: torch.Tensor | None = None

        def _hook(_module: torch.nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
            self._features = output

        self.model.avgpool.register_forward_hook(_hook)

        mean = torch.tensor([0.485, 0.456, 0.406], device=self.device, dtype=torch.float32)
        std = torch.tensor([0.229, 0.224, 0.225], device=self.device, dtype=torch.float32)
        self._mean = mean.view(1, 3, 1, 1)
        self._std = std.view(1, 3, 1, 1)

    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        if images.shape[1] == 1:
            images = images.repeat(1, 3, 1, 1)

        images = images.to(device=self.device, dtype=torch.float32)
        if float(images.min()) < 0.0:
            images = (images + 1.0) / 2.0

        images = F.interpolate(
            images,
            size=(self.resize, self.resize),
            mode="bilinear",
            align_corners=False,
        )
        images = (images - self._mean) / self._std

        with torch.no_grad():
            _ = self.model(images)

        if self._features is None:
            raise RuntimeError("Inception avgpool features were not captured.")

        feats = self._features.flatten(1)
        return feats.to(dtype=self.dtype)
