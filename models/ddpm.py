from __future__ import annotations

from typing import Any, Dict

import torch.nn as nn

from diffusion.unet import UNetModel

_DEFAULTS = {
    "image_size": 64,
    "num_channels": 128,
    "num_res_blocks": 2,
    "num_heads": 4,
    "num_heads_upsample": -1,
    "attention_resolutions": "16,8",
    "dropout": 0.0,
    "learn_sigma": False,
    "use_checkpoint": False,
    "use_scale_shift_norm": True,
}


def _default_channel_mult(image_size: int) -> tuple[int, ...]:
    if image_size == 256:
        return (1, 1, 2, 2, 4, 4)
    if image_size == 64:
        return (1, 2, 3, 4)
    if image_size == 32:
        return (1, 2, 2, 2)
    raise ValueError(f"Unsupported image size for channel_mult defaults: {image_size}")


def _parse_attention_resolutions(raw: Any, image_size: int) -> tuple[int, ...]:
    if raw is None:
        raw = _DEFAULTS["attention_resolutions"]

    if isinstance(raw, str):
        parts = [part.strip() for part in raw.split(",") if part.strip()]
        resolutions = [int(part) for part in parts]
    elif isinstance(raw, (list, tuple)):
        resolutions = [int(part) for part in raw]
    else:
        resolutions = [int(raw)]

    return tuple(int(image_size // res) for res in resolutions)


def _resolve_num_classes(p: Dict[str, Any]) -> int | None:
    model_cfg = p.get("model", {}) if isinstance(p.get("model"), dict) else {}
    data_cfg = p.get("data", {}) if isinstance(p.get("data"), dict) else {}

    if model_cfg.get("num_classes") is not None:
        return int(model_cfg["num_classes"])
    if data_cfg.get("num_classes") is not None:
        return int(data_cfg["num_classes"])
    return 1000


class Model(nn.Module):
    def __init__(self, p: Dict[str, Any]):
        super().__init__()

        data_cfg = p.get("data", {}) if isinstance(p.get("data"), dict) else {}
        model_cfg = p.get("model", {}) if isinstance(p.get("model"), dict) else {}

        image_size = int(data_cfg.get("image_size", _DEFAULTS["image_size"]))
        in_channels = int(data_cfg.get("channels", 3))

        model_channels = model_cfg.get("model_channels", model_cfg.get("num_channels"))
        if model_channels is None:
            model_channels = _DEFAULTS["num_channels"]
        model_channels = int(model_channels)

        num_res_blocks = int(model_cfg.get("num_res_blocks", _DEFAULTS["num_res_blocks"]))
        dropout = float(model_cfg.get("dropout", _DEFAULTS["dropout"]))

        learn_sigma = bool(model_cfg.get("learn_sigma", _DEFAULTS["learn_sigma"]))
        out_channels = in_channels * (2 if learn_sigma else 1)

        channel_mult = model_cfg.get("channel_mult")
        if channel_mult is None:
            channel_mult = _default_channel_mult(image_size)
        else:
            channel_mult = tuple(int(mult) for mult in channel_mult)

        attention_resolutions = _parse_attention_resolutions(
            model_cfg.get("attention_resolutions", model_cfg.get("attn_resolutions")),
            image_size,
        )

        conv_resample = bool(
            model_cfg.get("resamp_with_conv", model_cfg.get("conv_resample", True))
        )

        num_heads = int(model_cfg.get("num_heads", _DEFAULTS["num_heads"]))
        num_heads_upsample = int(
            model_cfg.get("num_heads_upsample", _DEFAULTS["num_heads_upsample"])
        )
        use_checkpoint = bool(model_cfg.get("use_checkpoint", _DEFAULTS["use_checkpoint"]))
        use_scale_shift_norm = bool(
            model_cfg.get("use_scale_shift_norm", _DEFAULTS["use_scale_shift_norm"])
        )

        class_cond = bool(model_cfg.get("class_cond", False))
        if model_cfg.get("num_classes") is not None:
            class_cond = True
        num_classes = _resolve_num_classes(p) if class_cond else None

        self.learn_sigma = learn_sigma
        self.unet = UNetModel(
            in_channels=in_channels,
            model_channels=model_channels,
            out_channels=out_channels,
            num_res_blocks=num_res_blocks,
            attention_resolutions=attention_resolutions,
            dropout=dropout,
            channel_mult=channel_mult,
            conv_resample=conv_resample,
            num_classes=num_classes,
            use_checkpoint=use_checkpoint,
            num_heads=num_heads,
            num_heads_upsample=num_heads_upsample,
            use_scale_shift_norm=use_scale_shift_norm,
        )

    def forward(self, x, t, y=None):
        return self.unet(x, t, y=y)

    def get_last_layer(self):
        return self.unet.out[-1].weight


__all__ = ["Model"]
