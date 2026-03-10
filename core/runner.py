from __future__ import annotations

from typing import Any, Dict, Optional
import json
import os
import shutil

import torch
from torch.utils.data import DataLoader, TensorDataset

from core.benchmark import prepare_benchmark_config
from datasets.loaders import build_dataloaders
from diffusion.schedule import NoiseSchedule
from training.objectives import make_epsilon_loss_fn
from training.engine import to_device
from training.checkpoint import save_checkpoint, load_checkpoint
from training.ema import EMA
from training.loggers import build_logger
from training.schedulers import build_scheduler
from core.openai_ddpm import build_model_and_diffusion, build_schedule_sampler
from core.naming import infer_run_dir_from_resume, resolve_run_dirs, resolve_run_id

try:
    import numpy as np
except Exception:  # pragma: no cover - optional dependency
    np = None


def _get(cfg: Dict[str, Any], path: str, default: Any = None) -> Any:
    current: Any = cfg
    for key in path.split("."):
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


def _ensure_section(cfg: Dict[str, Any], key: str) -> Dict[str, Any]:
    section = cfg.get(key)
    if not isinstance(section, dict):
        section = {}
        cfg[key] = section
    return section


def _seed_all(seed: Optional[int]) -> None:
    if seed is None:
        return
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _build_synthetic_loaders(cfg: Dict[str, Any]) -> dict:
    channels = int(_get(cfg, "data.channels", 1))
    image_size = int(_get(cfg, "data.image_size", 32))
    batch_size = int(_get(cfg, "loader.batch_size", 8))
    num_samples = int(_get(cfg, "data.num_samples", batch_size * 4))
    num_samples = max(1, num_samples)

    x = torch.randn(num_samples, channels, image_size, image_size).clamp(-1, 1)
    y = torch.randint(0, 10, (num_samples,))

    dataset = TensorDataset(x, y)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    return {"train": loader}


def _extract_x_y(batch: Any) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    if torch.is_tensor(batch):
        return batch, None
    if isinstance(batch, (tuple, list)):
        if len(batch) == 1:
            return batch[0], None
        if len(batch) >= 2:
            return batch[0], batch[1]
        raise TypeError("Sequence batch must have at least one element.")
    if isinstance(batch, dict):
        x = None
        for key in ("x0", "x", "image", "images"):
            if key in batch:
                x = batch[key]
                break
        if x is None:
            raise TypeError("Could not extract x from batch dict.")
        y = None
        for key in ("y", "label", "labels"):
            if key in batch:
                y = batch[key]
                break
        return x, y
    raise TypeError("Unsupported batch type for extracting x and y.")


def _build_model(cfg: Dict[str, Any], device: torch.device) -> torch.nn.Module:
    model_type = str(_get(cfg, "model.type", "ddpm")).lower()
    channels = int(_get(cfg, "data.channels", 1))

    if model_type == "toy":
        class ToyModel(torch.nn.Module):
            def __init__(self, channels: int) -> None:
                super().__init__()
                self.conv = torch.nn.Conv2d(channels, channels, kernel_size=1)

            def forward(self, x, t, y=None):
                return self.conv(x)

        model = ToyModel(channels=channels)
    else:
        model, _ = build_model_and_diffusion(cfg)

    return model.to(device)


def _json_default(value: Any) -> Any:
    if torch.is_tensor(value):
        if value.numel() == 1:
            return value.item()
        return value.detach().cpu().tolist()
    if np is not None and isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def train_from_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    prepare_benchmark_config(cfg)

    run_cfg = cfg.get("run", {})
    resume_path = run_cfg.get("resume") if isinstance(run_cfg, dict) else None
    if isinstance(resume_path, str) and resume_path.strip() == "":
        resume_path = None

    if resume_path:
        run_id, run_dir, ckpt_dir = infer_run_dir_from_resume(resume_path)
        resume_flag = True
    else:
        meta_cfg = cfg.get("_meta", {})
        config_path = meta_cfg.get("config_path") if isinstance(meta_cfg, dict) else None
        run_id = resolve_run_id(cfg, config_path=config_path)
        run_dir, ckpt_dir = resolve_run_dirs(cfg, run_id)
        resume_flag = False

    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(os.path.join(run_dir, "samples"), exist_ok=True)
    os.makedirs(os.path.join(run_dir, "eval"), exist_ok=True)

    run_section = _ensure_section(cfg, "run")
    run_section["id"] = run_id
    run_section["dir"] = run_dir

    checkpoint_section = _ensure_section(cfg, "checkpoint")
    checkpoint_section["dir"] = ckpt_dir

    logging_section = _ensure_section(cfg, "logging")
    logging_section["dir"] = run_dir

    wandb_section = cfg.get("wandb")
    if isinstance(wandb_section, dict) and wandb_section.get("enabled") is True:
        if not wandb_section.get("name"):
            wandb_section["name"] = run_id
        if not wandb_section.get("dir"):
            wandb_section["dir"] = run_dir

    meta_cfg = cfg.get("_meta", {})
    config_path = meta_cfg.get("config_path") if isinstance(meta_cfg, dict) else None
    overrides = meta_cfg.get("overrides", []) if isinstance(meta_cfg, dict) else []
    should_overwrite = not resume_flag

    if config_path and os.path.isfile(config_path):
        snapshot_path = os.path.join(run_dir, "config.toml")
        if should_overwrite or not os.path.exists(snapshot_path):
            shutil.copy2(config_path, snapshot_path)

    if overrides:
        overrides_path = os.path.join(run_dir, "overrides.txt")
        if should_overwrite or not os.path.exists(overrides_path):
            with open(overrides_path, "w", encoding="utf-8") as f:
                f.write("\n".join(str(override) for override in overrides) + "\n")

    resolved_path = os.path.join(run_dir, "config.resolved.json")
    if should_overwrite or not os.path.exists(resolved_path):
        with open(resolved_path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2, ensure_ascii=True, default=_json_default)

    device_str = _get(cfg, "run.device", "cpu")
    seed = _get(cfg, "run.seed", 0)
    steps = _get(cfg, "training.steps")
    max_steps = _get(cfg, "training.max_steps")
    epochs = int(_get(cfg, "training.epochs", 1))
    if steps is not None and max_steps is not None:
        raise ValueError("Specify only one of training.steps or training.max_steps.")
    if steps is None:
        steps = max_steps
    steps_value = int(steps) if steps is not None else 0
    if steps_value > 0 and epochs > 0:
        raise ValueError(
            "training.steps and training.epochs cannot both be > 0; set one to 0."
        )
    grad_clip = _get(cfg, "training.grad_clip")
    ckpt_dir = _get(cfg, "checkpoint.dir", "checkpoints")
    ckpt_every_epochs = int(_get(cfg, "checkpoint.every_epochs", 0))
    logger, log_every, jsonl_path = build_logger(cfg, resume=resume_flag)
    max_steps_value = steps_value if steps is not None and steps_value > 0 else None
    eval_cfg = cfg.get("eval", {})
    if not isinstance(eval_cfg, dict):
        eval_cfg = {}
    eval_enabled = bool(eval_cfg.get("enabled", False))
    every_epochs = int(eval_cfg.get("every_epochs", 0) or 0)
    every_steps = int(eval_cfg.get("every_steps", 0) or 0)
    at_end = bool(eval_cfg.get("at_end", False))
    last_eval_step: int | None = None

    def _should_eval_step(step: int) -> bool:
        return eval_enabled and every_steps > 0 and (step % every_steps == 0)

    def _should_eval_epoch(epoch_1based: int) -> bool:
        return eval_enabled and every_epochs > 0 and (epoch_1based % every_epochs == 0)

    device = torch.device(device_str)
    _seed_all(seed)

    data_name = str(_get(cfg, "data.name", "synthetic")).lower()
    if data_name == "synthetic":
        loaders = _build_synthetic_loaders(cfg)
        train_loader = loaders["train"]
    else:
        data_cfg = cfg.get("data", {})
        if not isinstance(data_cfg, dict):
            data_cfg = {}
        loaders, _ = build_dataloaders(
            name=_get(cfg, "data.name"),
            root=_get(cfg, "data.root"),
            batch_size=int(_get(cfg, "loader.batch_size", 1)),
            num_workers=int(_get(cfg, "loader.num_workers", 0)),
            val_split=int(_get(cfg, "data.val_split", 0)),
            seed=int(_get(cfg, "run.seed", 0)),
            augment=bool(_get(cfg, "data.augment", True)),
            output_range=_get(cfg, "data.output_range", "-1,1"),
            image_size=_get(cfg, "data.image_size"),
            download=bool(_get(cfg, "data.download", True)),
            pin_memory=bool(_get(cfg, "loader.pin_memory", True)),
            persistent_workers=bool(_get(cfg, "loader.persistent_workers", True)),
            drop_last=bool(_get(cfg, "loader.drop_last", True)),
            manifest_path=_get(cfg, "data.manifest_path"),
            imbalance_factor=data_cfg.get("imbalance_factor", None),
            imbalance_type=data_cfg.get("imbalance_type", "exp"),
        )
        train_loader = loaders["train"]

    model_type = str(_get(cfg, "model.type", "ddpm")).lower()
    use_openai = model_type != "toy"

    want_labels = bool(
        _get(cfg, "training.use_labels", False)
        or _get(cfg, "model.class_cond", False)
        or _get(cfg, "model.num_classes") is not None
    )

    if use_openai:
        model, diffusion = build_model_and_diffusion(cfg)
        model = model.to(device)
        schedule_sampler = build_schedule_sampler(cfg, diffusion)
        use_labels = want_labels
        microbatch = int(_get(cfg, "training.microbatch", -1) or -1)
        lr_anneal_steps = int(_get(cfg, "training.lr_anneal_steps", 0) or 0)
    else:
        model = _build_model(cfg, device=device)
        diffusion = None
        schedule_sampler = None
        use_labels = want_labels
        microbatch = -1
        lr_anneal_steps = 0

        sched = NoiseSchedule(
            alpha=float(_get(cfg, "diffusion.alpha", 1.0)),
            diffusion_steps=int(_get(cfg, "diffusion.steps", 1000)),
            time_spacing=_get(cfg, "diffusion.time_spacing", "linear"),
            scale=_get(cfg, "diffusion.scale", "scale_preserving"),
            device=device,
            dtype=torch.float32,
        )

        loss_fn = make_epsilon_loss_fn(
            schedule=sched,
            alpha=float(_get(cfg, "diffusion.alpha", 1.0)),
            beta=float(_get(cfg, "diffusion.beta", 0.0)),
            noise_mode=_get(cfg, "diffusion.noise_mode", "pvn"),
            lploss=float(_get(cfg, "diffusion.lploss", 2.0)),
            rescale_timesteps=bool(_get(cfg, "diffusion.rescale_timesteps", True)),
            clamp_a=_get(cfg, "diffusion.clamp_a"),
            clamp_v=_get(cfg, "diffusion.clamp_v"),
            clamp_eps=_get(cfg, "diffusion.clamp_eps"),
            use_labels=use_labels,
        )

    optim_name = str(_get(cfg, "optim.name", "adam")).lower()
    lr = float(_get(cfg, "optim.lr", 1e-4))
    weight_decay = float(_get(cfg, "optim.weight_decay", 0.0))
    if optim_name == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optim_name == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unsupported optimizer: {optim_name}")

    scheduler = build_scheduler(cfg, optimizer)
    base_lrs = [group.get("lr", lr) for group in optimizer.param_groups]
    ema = EMA(model, decay=float(_get(cfg, "ema.rate", 0.999))) if _get(cfg, "ema.enabled", False) else None

    if resume_path:
        ckpt = load_checkpoint(
            resume_path, model, optimizer, map_location=device, ema=ema, scheduler=scheduler
        )
        start_epoch = int(ckpt["epoch"]) + 1
        global_step = int(ckpt["step"])
    else:
        start_epoch = 0
        global_step = 0

    def run_eval(epoch: int, step: int) -> float | None:
        nonlocal last_eval_step
        if last_eval_step == step:
            return None
        last_eval_step = step
        eval_ckpt_path = os.path.join(ckpt_dir, f"eval_epoch_{epoch}_step_{step}.pt")
        save_checkpoint(
            eval_ckpt_path,
            model,
            optimizer,
            epoch=epoch,
            step=step,
            extra={"cfg": cfg, "purpose": "eval"},
            ema=ema,
            scheduler=scheduler,
        )
        from core.eval_fid import evaluate_fid_from_checkpoint

        with torch.no_grad():
            out = evaluate_fid_from_checkpoint(
                eval_ckpt_path,
                cfg=cfg,
                overrides=None,
                append_jsonl=False,
            )
        fid = float(out["fid"])
        logger.log({"fid": fid, "epoch": int(epoch)}, step=step)
        return fid

    ckpt_every_steps = int(_get(cfg, "checkpoint.every_steps", 0) or 0)
    epochs_value = epochs if epochs is not None else 1
    if epochs_value <= 0:
        epochs_value = None

    def _anneal_lr(step: int) -> None:
        if lr_anneal_steps <= 0:
            return
        if scheduler is not None:
            return
        frac_done = min(float(step) / float(lr_anneal_steps), 1.0)
        for base_lr, group in zip(base_lrs, optimizer.param_groups):
            group["lr"] = float(base_lr) * (1.0 - frac_done)

    def _backward_openai(batch_tensor: torch.Tensor, labels: Optional[torch.Tensor]) -> float:
        if not torch.is_floating_point(batch_tensor):
            batch_tensor = batch_tensor.float()
        batch_size = int(batch_tensor.shape[0])
        micro = microbatch if microbatch > 0 else batch_size
        total_loss = 0.0
        total_seen = 0

        for idx in range(0, batch_size, micro):
            micro_x = batch_tensor[idx : idx + micro]
            micro_y = labels[idx : idx + micro] if labels is not None else None
            t, weights = schedule_sampler.sample(micro_x.shape[0], device)
            model_kwargs = {"y": micro_y} if use_labels and micro_y is not None else {}
            losses = diffusion.training_losses(model, micro_x, t, model_kwargs=model_kwargs)
            if hasattr(schedule_sampler, "update_with_local_losses"):
                schedule_sampler.update_with_local_losses(t, losses["loss"].detach())
            loss = (losses["loss"] * weights).mean()
            loss.backward()
            total_loss += float(loss.item()) * micro_x.shape[0]
            total_seen += micro_x.shape[0]

        return total_loss / max(total_seen, 1)

    epoch = start_epoch
    while True:
        if epochs_value is not None and epoch >= start_epoch + epochs_value:
            break
        model.train()
        for batch in train_loader:
            next_step = global_step + 1
            if scheduler is not None:
                scheduler.step(next_step)
            _anneal_lr(next_step)

            batch = to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)

            if use_openai:
                x0, y = _extract_x_y(batch)
                loss_value = _backward_openai(x0, y)
            else:
                loss = loss_fn(model, batch)
                loss.backward()
                loss_value = float(loss.item())

            if grad_clip is not None and float(grad_clip) > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
            optimizer.step()
            if ema is not None:
                ema.update(model)
            global_step = next_step

            if _should_eval_step(global_step):
                run_eval(epoch + 1, global_step)

            if log_every > 0 and (global_step % log_every == 0):
                lr = optimizer.param_groups[0].get("lr", None)
                metrics = {
                    "loss": float(loss_value),
                    "lr": float(lr) if lr is not None else None,
                    "epoch": int(epoch),
                }
                logger.log(metrics, step=global_step)

            if ckpt_every_steps > 0 and (global_step % ckpt_every_steps == 0):
                save_checkpoint(
                    os.path.join(ckpt_dir, f"step_{global_step}.pt"),
                    model,
                    optimizer,
                    epoch=epoch,
                    step=global_step,
                    extra={"cfg": cfg},
                    ema=ema,
                    scheduler=scheduler,
                )

            if max_steps_value is not None and global_step >= max_steps_value:
                break

        if _should_eval_epoch(epoch + 1):
            run_eval(epoch + 1, global_step)

        if (
            ckpt_every_epochs > 0
            and (epoch + 1) % ckpt_every_epochs == 0
            and (max_steps_value is None or global_step < max_steps_value)
        ):
            save_checkpoint(
                os.path.join(ckpt_dir, f"epoch_{epoch + 1}.pt"),
                model,
                optimizer,
                epoch=epoch,
                step=global_step,
                extra={"cfg": cfg},
                ema=ema,
                scheduler=scheduler,
            )

        if max_steps_value is not None and global_step >= max_steps_value:
            break

        epoch += 1

    final_path = os.path.join(ckpt_dir, "last.pt")
    save_checkpoint(
        final_path,
        model,
        optimizer,
        epoch=epoch,
        step=global_step,
        extra={"cfg": cfg},
        ema=ema,
        scheduler=scheduler,
    )

    if at_end and eval_enabled:
        run_eval(epoch + 1, global_step)

    logger.close()

    logging_cfg = cfg.get("logging", {})
    if not isinstance(logging_cfg, dict):
        logging_cfg = {}
    summary = {
        "final_step": global_step,
        "final_checkpoint": final_path,
        "run_id": run_id,
        "run_dir": run_dir,
        "checkpoint_dir": ckpt_dir,
    }
    summary["log_dir"] = logging_cfg.get("dir", ckpt_dir)
    summary["metrics_jsonl"] = jsonl_path
    return summary
