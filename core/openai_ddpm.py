from __future__ import annotations

from typing import Any, Dict, Tuple

import torch

from datasets.vision import dataset_meta
import diffusion.gaussian_diffusion as gd
from diffusion.noise_samplers import PVNNoiseSampler
from diffusion.resample import create_named_schedule_sampler
from diffusion.respace import SpacedDiffusion, space_timesteps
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
    "sigma_small": False,
    "class_cond": False,
    "diffusion_steps": 1000,
    "noise_schedule": "linear",
    "timestep_respacing": "",
    "use_kl": False,
    "predict_xstart": False,
    "rescale_timesteps": True,
    "rescale_learned_sigmas": True,
    "use_checkpoint": False,
    "use_scale_shift_norm": True,
    "noise_sampler": "gaussian",
    "pvn_alpha": 2.0,
    "pvn_beta": 0.0,
    "pvn_mode": "isotropic",
    "pvn_clamp_p": None,
    "pvn_clamp_v": None,
    "pvn_clamp_eps": None,
}


def _get(cfg: Dict[str, Any], path: str, default: Any = None) -> Any:
    current: Any = cfg
    for key in path.split("."):
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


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


def _resolve_num_classes(cfg: Dict[str, Any]) -> int | None:
    model_cfg = cfg.get("model", {}) if isinstance(cfg.get("model"), dict) else {}
    data_cfg = cfg.get("data", {}) if isinstance(cfg.get("data"), dict) else {}

    if model_cfg.get("num_classes") is not None:
        return int(model_cfg["num_classes"])
    if data_cfg.get("num_classes") is not None:
        return int(data_cfg["num_classes"])

    dataset_name = data_cfg.get("name")
    if dataset_name:
        try:
            meta = dataset_meta(str(dataset_name))
        except Exception:
            meta = None
        if isinstance(meta, dict) and meta.get("num_classes") is not None:
            return int(meta["num_classes"])

    return 1000


def build_model_and_diffusion(cfg: Dict[str, Any]) -> Tuple[torch.nn.Module, gd.GaussianDiffusion]:
    model_cfg = cfg.get("model", {}) if isinstance(cfg.get("model"), dict) else {}
    data_cfg = cfg.get("data", {}) if isinstance(cfg.get("data"), dict) else {}

    image_size = int(_get(cfg, "data.image_size", _DEFAULTS["image_size"]))
    in_channels = int(_get(cfg, "data.channels", 3))

    model_channels = _get(cfg, "model.num_channels", None)
    if model_channels is None:
        model_channels = _get(cfg, "model.model_channels", _DEFAULTS["num_channels"])
    model_channels = int(model_channels)

    num_res_blocks = int(_get(cfg, "model.num_res_blocks", _DEFAULTS["num_res_blocks"]))
    dropout = float(_get(cfg, "model.dropout", _DEFAULTS["dropout"]))

    learn_sigma = bool(_get(cfg, "model.learn_sigma", _DEFAULTS["learn_sigma"]))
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

    num_heads = int(_get(cfg, "model.num_heads", _DEFAULTS["num_heads"]))
    num_heads_upsample = int(
        _get(cfg, "model.num_heads_upsample", _DEFAULTS["num_heads_upsample"])
    )
    use_checkpoint = bool(_get(cfg, "model.use_checkpoint", _DEFAULTS["use_checkpoint"]))
    use_scale_shift_norm = bool(
        _get(cfg, "model.use_scale_shift_norm", _DEFAULTS["use_scale_shift_norm"])
    )

    class_cond = bool(
        _get(cfg, "training.use_labels", _DEFAULTS["class_cond"]) or model_cfg.get("class_cond", False)
    )
    num_classes = _resolve_num_classes(cfg) if class_cond else None

    model = UNetModel(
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

    steps = int(_get(cfg, "diffusion.steps", _DEFAULTS["diffusion_steps"]))
    noise_schedule = str(_get(cfg, "diffusion.noise_schedule", _DEFAULTS["noise_schedule"]))
    timestep_respacing = _get(cfg, "diffusion.timestep_respacing", _DEFAULTS["timestep_respacing"])
    use_kl = bool(_get(cfg, "diffusion.use_kl", _DEFAULTS["use_kl"]))
    predict_xstart = bool(_get(cfg, "diffusion.predict_xstart", _DEFAULTS["predict_xstart"]))
    rescale_timesteps = bool(
        _get(cfg, "diffusion.rescale_timesteps", _DEFAULTS["rescale_timesteps"])
    )
    rescale_learned_sigmas = bool(
        _get(cfg, "diffusion.rescale_learned_sigmas", _DEFAULTS["rescale_learned_sigmas"])
    )
    sigma_small = bool(_get(cfg, "diffusion.sigma_small", _DEFAULTS["sigma_small"]))

    noise_sampler = str(_get(cfg, "diffusion.noise_sampler", _DEFAULTS["noise_sampler"]))
    pvn_alpha = _get(cfg, "diffusion.pvn_alpha", _DEFAULTS["pvn_alpha"])
    pvn_beta = _get(cfg, "diffusion.pvn_beta", _DEFAULTS["pvn_beta"])
    pvn_mode = _get(cfg, "diffusion.pvn_mode", _DEFAULTS["pvn_mode"])
    pvn_clamp_p = _get(cfg, "diffusion.pvn_clamp_p", _DEFAULTS["pvn_clamp_p"])
    pvn_clamp_v = _get(cfg, "diffusion.pvn_clamp_v", _DEFAULTS["pvn_clamp_v"])
    pvn_clamp_eps = _get(cfg, "diffusion.pvn_clamp_eps", _DEFAULTS["pvn_clamp_eps"])

    betas = gd.get_named_beta_schedule(noise_schedule, steps)

    if use_kl:
        loss_type = gd.LossType.RESCALED_KL
    elif rescale_learned_sigmas:
        loss_type = gd.LossType.RESCALED_MSE
    else:
        loss_type = gd.LossType.MSE

    model_mean_type = gd.ModelMeanType.START_X if predict_xstart else gd.ModelMeanType.EPSILON

    if learn_sigma:
        model_var_type = gd.ModelVarType.LEARNED_RANGE
    else:
        model_var_type = gd.ModelVarType.FIXED_SMALL if sigma_small else gd.ModelVarType.FIXED_LARGE

    if not timestep_respacing:
        timestep_respacing = [steps]

    ns = None
    if noise_sampler.lower() == "pvn":
        ns = PVNNoiseSampler(
            alpha=float(pvn_alpha),
            beta=float(pvn_beta),
            mode=str(pvn_mode),
            clamp_p=pvn_clamp_p,
            clamp_v=pvn_clamp_v,
            clamp_eps=pvn_clamp_eps,
        )

    diffusion = SpacedDiffusion(
        use_timesteps=space_timesteps(steps, timestep_respacing),
        betas=betas,
        model_mean_type=model_mean_type,
        model_var_type=model_var_type,
        loss_type=loss_type,
        rescale_timesteps=rescale_timesteps,
        noise_sampler=ns,
    )

    return model, diffusion


def build_schedule_sampler(cfg: Dict[str, Any], diffusion: gd.GaussianDiffusion):
    name = _get(cfg, "training.schedule_sampler", None)
    if name is None:
        name = _get(cfg, "diffusion.schedule_sampler", "uniform")
    return create_named_schedule_sampler(str(name), diffusion)
