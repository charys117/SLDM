from __future__ import annotations

import copy
import json
import os
from typing import Any

import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision.utils import save_image

from core.benchmark import prepare_benchmark_config
from core.config import apply_overrides
from core.naming import infer_run_dir_from_resume
from datasets.loaders import build_dataloaders
from diffusion.sampling import GaussianSampler, PVNSampler
from diffusion.schedule import NoiseSchedule
from metrics import RunningFeatureStats, frechet_distance, get_feature_extractor
from training.ema import EMA
from core.openai_ddpm import build_model_and_diffusion


def _get(cfg: dict, path: str, default: Any = None) -> Any:
    current: Any = cfg
    for key in path.split("."):
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


def _build_model(cfg: dict, device: torch.device) -> torch.nn.Module:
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


def _resolve_split(loaders: dict, split: str) -> str:
    if split in loaders:
        return split
    for fallback in ("test", "val", "train"):
        if fallback in loaders:
            return fallback
    raise ValueError("No dataloaders available to select a split.")


def _choose_loader(loaders: dict, split: str) -> DataLoader:
    split_name = _resolve_split(loaders, split)
    return loaders[split_name]


def _extract_images_and_labels(
    batch: Any,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if torch.is_tensor(batch):
        return batch, None
    if isinstance(batch, (tuple, list)):
        if not batch:
            raise TypeError("Sequence batch must have at least one element.")
        images = batch[0]
        labels = batch[1] if len(batch) >= 2 else None
    elif isinstance(batch, dict):
        images = None
        for key in ("images", "image", "x", "x0"):
            if key in batch:
                images = batch[key]
                break
        if images is None and batch:
            images = next(iter(batch.values()))
        labels = None
        for key in ("labels", "label", "y"):
            if key in batch:
                labels = batch[key]
                break
    else:
        raise TypeError(f"Unsupported batch type: {type(batch).__name__}")

    if not torch.is_tensor(images):
        raise TypeError("Batch does not contain an image tensor.")
    if labels is not None and not torch.is_tensor(labels):
        labels = torch.as_tensor(labels)
    return images, labels


def _iter_images_and_labels(
    loader: DataLoader,
    device: torch.device | str,
):
    for batch in loader:
        images, labels = _extract_images_and_labels(batch)
        labels_on_device = labels.to(device) if labels is not None else None
        yield images.to(device), labels_on_device


def _iter_images(loader: DataLoader, device: torch.device | str):
    for images, _labels in _iter_images_and_labels(loader, device):
        yield images


def _compute_stats_from_loader(
    extractor,
    loader: DataLoader,
    num: int,
    device: torch.device | str,
    *,
    show_progress: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    if num <= 0:
        raise ValueError("num must be positive.")

    stats: RunningFeatureStats | None = None
    collected = 0
    progress = None
    if show_progress:
        from tqdm import tqdm

        progress = tqdm(total=num, desc="real", unit="img")

    try:
        with torch.no_grad():
            for images in _iter_images(loader, device):
                if collected >= num:
                    break
                if images.shape[0] == 0:
                    continue
                if images.shape[0] + collected > num:
                    images = images[: num - collected]
                feats = extractor(images)
                if stats is None:
                    stats = RunningFeatureStats(dim=int(feats.shape[1]))
                stats.update(feats)
                collected = stats.n
                if progress is not None:
                    progress.update(int(images.shape[0]))
                if collected >= num:
                    break
    finally:
        if progress is not None:
            progress.close()

    if stats is None:
        raise ValueError("No images were available to compute statistics.")

    mu, cov = stats.finalize()
    return mu.detach().cpu().to(torch.float64), cov.detach().cpu().to(torch.float64)


def _infer_num_classes(cfg: dict) -> int:
    benchmark_counts = _get(cfg, "benchmark.class_counts")
    if isinstance(benchmark_counts, list) and benchmark_counts:
        return len(benchmark_counts)

    data_num_classes = _get(cfg, "data.num_classes")
    if data_num_classes is not None:
        return int(data_num_classes)

    model_num_classes = _get(cfg, "model.num_classes")
    if model_num_classes is not None:
        return int(model_num_classes)

    return 10


def _compute_class_centroids(
    extractor,
    loader: DataLoader,
    device: torch.device | str,
    *,
    num_classes: int,
    max_samples: int,
) -> dict | None:
    if max_samples <= 0:
        return None

    sums: torch.Tensor | None = None
    counts = torch.zeros(int(num_classes), dtype=torch.long)
    collected = 0

    with torch.no_grad():
        for images, labels in _iter_images_and_labels(loader, device):
            if labels is None:
                return None
            labels = labels.view(-1).long()
            if labels.shape[0] != images.shape[0]:
                raise ValueError("Loader labels must align with batch size for diagnostics.")
            if images.shape[0] == 0:
                continue
            if collected >= max_samples:
                break
            if collected + images.shape[0] > max_samples:
                keep = max_samples - collected
                images = images[:keep]
                labels = labels[:keep]

            feats = extractor(images).detach()
            if sums is None:
                sums = torch.zeros(
                    int(num_classes),
                    int(feats.shape[1]),
                    device=feats.device,
                    dtype=feats.dtype,
                )

            unique_labels = torch.unique(labels)
            for class_idx_tensor in unique_labels:
                class_idx = int(class_idx_tensor.item())
                if class_idx < 0 or class_idx >= int(num_classes):
                    continue
                mask = labels == class_idx
                sums[class_idx] += feats[mask].sum(dim=0)
                counts[class_idx] += int(mask.sum().item())
            collected += int(images.shape[0])

    if sums is None:
        return None

    valid = counts > 0
    if not torch.any(valid):
        return None

    centroids = sums[valid] / counts[valid].to(device=sums.device, dtype=sums.dtype).unsqueeze(1)
    class_ids = torch.nonzero(valid, as_tuple=False).view(-1)
    return {
        "class_ids": class_ids.cpu(),
        "centroids": centroids.detach().cpu(),
        "counts": counts.cpu(),
    }


def _assign_to_class_centroids(
    feats: torch.Tensor,
    centroids: torch.Tensor,
    class_ids: torch.Tensor,
) -> torch.Tensor:
    if centroids.numel() == 0 or class_ids.numel() == 0:
        return torch.empty(0, dtype=torch.long, device=feats.device)

    distances = torch.cdist(feats.float(), centroids.float())
    nearest = torch.argmin(distances, dim=1)
    return class_ids.to(device=feats.device, dtype=torch.long)[nearest]


def _save_sample_grid(images: torch.Tensor, path: str, *, nrow: int) -> None:
    if images.numel() == 0:
        return
    normalized = images.detach().cpu().add(1.0).div(2.0).clamp(0.0, 1.0)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    save_image(normalized, path, nrow=max(int(nrow), 1))


def _build_real_loaders_from_cfg(cfg: dict) -> dict:
    prepare_benchmark_config(cfg)

    data_name = str(_get(cfg, "data.name", "synthetic")).lower()
    if data_name == "synthetic":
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

    loaders, _ = build_dataloaders(
        name=_get(cfg, "data.name"),
        root=_get(cfg, "data.root"),
        batch_size=int(
            _get(cfg, "eval.batch_size", _get(cfg, "loader.batch_size", 1))
        ),
        num_workers=int(_get(cfg, "loader.num_workers", 0)),
        val_split=_get(cfg, "data.val_split", 0),
        seed=int(_get(cfg, "run.seed", 0)),
        augment=False,
        output_range=_get(cfg, "data.output_range", "-1,1"),
        image_size=_get(cfg, "data.image_size"),
        download=bool(_get(cfg, "data.download", True)),
        pin_memory=bool(_get(cfg, "loader.pin_memory", True)),
        persistent_workers=bool(_get(cfg, "loader.persistent_workers", True)),
        drop_last=False,
        manifest_path=_get(cfg, "data.manifest_path"),
    )
    return loaders


def _seeded_generator(
    device: torch.device,
    seed: int | None,
) -> torch.Generator | None:
    if seed is None:
        return None
    if device.type == "cuda":
        generator = torch.Generator(device="cuda")
    else:
        generator = torch.Generator()
    generator.manual_seed(int(seed))
    return generator


def _sanitize_name(name: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in "._-" else "-" for ch in name)
    return cleaned or "value"


def evaluate_fid_from_checkpoint(
    checkpoint_path: str,
    cfg: dict | None = None,
    overrides: list[str] | None = None,
    *,
    append_jsonl: bool = True,
    show_progress: bool | None = None,
) -> dict:
    _, run_dir, _ = infer_run_dir_from_resume(checkpoint_path)

    cfg_data: dict | None
    if cfg is not None:
        cfg_data = copy.deepcopy(cfg)
    else:
        resolved_path = os.path.join(run_dir, "config.resolved.json")
        cfg_data = None
        if os.path.isfile(resolved_path):
            with open(resolved_path, "r", encoding="utf-8") as f:
                cfg_data = json.load(f)

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if cfg_data is None:
        extra_cfg = None
        if isinstance(checkpoint, dict):
            extra = checkpoint.get("extra")
            if isinstance(extra, dict):
                extra_cfg = extra.get("cfg")
        if isinstance(extra_cfg, dict):
            cfg_data = extra_cfg

    if cfg_data is None:
        raise FileNotFoundError("Unable to resolve config for the checkpoint.")

    if overrides:
        apply_overrides(cfg_data, overrides)

    prepare_benchmark_config(cfg_data)

    device = torch.device(_get(cfg_data, "run.device", "cpu"))
    if show_progress is None:
        show_progress = bool(_get(cfg_data, "eval.progress", False))

    model_type = str(_get(cfg_data, "model.type", "ddpm")).lower()

    if model_type == "toy":
        model = _build_model(cfg_data, device=device)
        diffusion = None
    else:
        model, diffusion = build_model_and_diffusion(cfg_data)
        model = model.to(device)

    model.load_state_dict(checkpoint["model"])

    use_ema = bool(_get(cfg_data, "eval.use_ema", False))
    if use_ema and checkpoint.get("ema") is not None:
        ema = EMA(model, decay=float(_get(cfg_data, "ema.rate", 0.99)))
        ema.load_state_dict(checkpoint["ema"])
        ema.copy_to(model)
    elif use_ema:
        print("EMA enabled but no EMA found in checkpoint.")

    model.eval()

    if model_type == "toy":
        steps = _get(cfg_data, "eval.steps")
        if steps is None:
            steps = _get(cfg_data, "diffusion.steps", 1000)
        steps = int(steps)

        alpha = float(_get(cfg_data, "diffusion.alpha", 1.0))
        beta = float(_get(cfg_data, "diffusion.beta", 0.0))
        rescale_timesteps = bool(_get(cfg_data, "diffusion.rescale_timesteps", True))
        noise_mode = str(_get(cfg_data, "diffusion.noise_mode", "pvn")).lower()

        schedule = NoiseSchedule(
            alpha=alpha,
            diffusion_steps=steps,
            time_spacing=_get(cfg_data, "diffusion.time_spacing", "linear"),
            scale=_get(cfg_data, "diffusion.scale", "scale_preserving"),
            device=device,
            dtype=torch.float32,
        )

        if noise_mode == "gaussian":
            sampler = GaussianSampler(
                schedule,
                rescale_timesteps=rescale_timesteps,
                device=device,
                dtype=torch.float32,
            )
        elif noise_mode == "pvn":
            clamp_p = _get(cfg_data, "eval.clamp_p")
            if clamp_p is None:
                clamp_p = _get(cfg_data, "diffusion.clamp_a")
            clamp_v = _get(cfg_data, "eval.clamp_v")
            if clamp_v is None:
                clamp_v = _get(cfg_data, "diffusion.clamp_v")
            sampler = PVNSampler(
                schedule,
                alpha=alpha,
                beta=beta,
                rescale_timesteps=rescale_timesteps,
                clamp_p=clamp_p,
                clamp_v=clamp_v,
                device=device,
                dtype=torch.float32,
            )
        elif noise_mode == "a_mixture":
            raise NotImplementedError(
                "FID eval does not yet implement sampling for noise_mode='a_mixture'."
            )
        else:
            raise ValueError(f"Unsupported diffusion.noise_mode: {noise_mode}")

    extractor_name = str(
        _get(cfg_data, "eval.fid.feature_extractor", "inception_v3")
    )
    weights = _get(cfg_data, "eval.fid.weights", "DEFAULT")
    extractor = get_feature_extractor(extractor_name, device=device, weights=weights)

    eval_dir = os.path.join(run_dir, "eval")
    os.makedirs(eval_dir, exist_ok=True)

    num_generated = int(_get(cfg_data, "eval.num_generated", 5000))
    num_real = _get(cfg_data, "eval.num_real")
    if num_real is None:
        num_real = num_generated
    num_real = int(num_real)

    if num_generated <= 0 or num_real <= 0:
        raise ValueError("num_generated and num_real must be positive.")

    requested_split = str(_get(cfg_data, "eval.real_split", "test"))
    dataset_name = _sanitize_name(str(_get(cfg_data, "data.name", "data")))
    extractor_tag = _sanitize_name(extractor_name)
    diagnostics_cfg = _get(cfg_data, "eval.diagnostics", {})
    if not isinstance(diagnostics_cfg, dict):
        diagnostics_cfg = {}
    save_grid_enabled = bool(diagnostics_cfg.get("save_grid", False))
    grid_num_images = int(diagnostics_cfg.get("grid_num_images", min(num_generated, 16)))
    grid_nrow = int(diagnostics_cfg.get("grid_nrow", 4))
    coverage_enabled = bool(diagnostics_cfg.get("coverage", False))
    coverage_real_samples = int(
        diagnostics_cfg.get(
            "coverage_real_samples",
            max(num_real, _infer_num_classes(cfg_data) * 8),
        )
    )
    class_order = _get(cfg_data, "benchmark.class_order")
    if isinstance(class_order, list) and class_order:
        class_order = [str(name) for name in class_order]
    else:
        class_order = [str(idx) for idx in range(_infer_num_classes(cfg_data))]

    cache_real = bool(_get(cfg_data, "eval.fid.cache_real_stats", True))
    configured_real_stats_path = _get(cfg_data, "eval.fid.real_stats_path")
    cache_path = (
        str(configured_real_stats_path)
        if configured_real_stats_path
        else os.path.join(
            eval_dir,
            f"fid_real_{dataset_name}_{requested_split}_{num_real}_{extractor_tag}.pt",
        )
    )

    split_used = requested_split
    loaders: dict | None = None
    real_loader: DataLoader | None = None
    if os.path.isfile(cache_path):
        cached = torch.load(cache_path, map_location="cpu")
        real_mu = cached["mu"]
        real_cov = cached["cov"]
    else:
        loaders = _build_real_loaders_from_cfg(cfg_data)
        split_used = _resolve_split(loaders, requested_split)
        real_loader = _choose_loader(loaders, requested_split)
        if not configured_real_stats_path:
            cache_path = os.path.join(
                eval_dir,
                f"fid_real_{dataset_name}_{split_used}_{num_real}_{extractor_tag}.pt",
            )
        if os.path.isfile(cache_path):
            cached = torch.load(cache_path, map_location="cpu")
            real_mu = cached["mu"]
            real_cov = cached["cov"]
        else:
            real_mu, real_cov = _compute_stats_from_loader(
                extractor,
                real_loader,
                num_real,
                device,
                show_progress=bool(show_progress),
            )
            if cache_real or configured_real_stats_path:
                os.makedirs(os.path.dirname(cache_path), exist_ok=True)
                torch.save({"mu": real_mu, "cov": real_cov}, cache_path)

    diagnostics_state: dict[str, Any] | None = None
    if coverage_enabled:
        if loaders is None:
            loaders = _build_real_loaders_from_cfg(cfg_data)
            split_used = _resolve_split(loaders, requested_split)
        if real_loader is None:
            real_loader = _choose_loader(loaders, requested_split)
        num_classes_for_diag = max(_infer_num_classes(cfg_data), len(class_order))
        centroid_state = _compute_class_centroids(
            extractor,
            real_loader,
            device,
            num_classes=num_classes_for_diag,
            max_samples=coverage_real_samples,
        )
        if centroid_state is not None:
            diagnostics_state = {
                "class_ids": centroid_state["class_ids"].to(device=device, dtype=torch.long),
                "centroids": centroid_state["centroids"].to(device=device, dtype=torch.float32),
                "real_class_counts": centroid_state["counts"].clone(),
                "generated_class_counts": torch.zeros(num_classes_for_diag, dtype=torch.long),
            }

    batch_size = int(_get(cfg_data, "eval.batch_size", 256))
    channels = int(_get(cfg_data, "data.channels", 1))
    image_size = int(_get(cfg_data, "data.image_size", 32))
    clip_denoised = bool(_get(cfg_data, "eval.clip_denoised", True))

    seed = _get(cfg_data, "run.seed")
    generator = _seeded_generator(device, seed if seed is not None else None)
    use_labels = bool(
        _get(cfg_data, "training.use_labels", False)
        or _get(cfg_data, "model.class_cond", False)
        or _get(cfg_data, "model.num_classes") is not None
    )
    num_classes = getattr(model, "num_classes", None)
    use_ddim = bool(_get(cfg_data, "eval.use_ddim", False))
    ddim_eta = float(_get(cfg_data, "eval.ddim_eta", 0.0))

    gen_stats: RunningFeatureStats | None = None
    generated = 0
    grid_batches: list[torch.Tensor] = []
    progress = None
    if show_progress:
        from tqdm import tqdm

        progress = tqdm(total=num_generated, desc="generated", unit="img")

    try:
        with torch.no_grad():
            while generated < num_generated:
                b = min(batch_size, num_generated - generated)
                model_kwargs = {}
                if use_labels and num_classes is not None:
                    model_kwargs["y"] = torch.randint(
                        low=0, high=int(num_classes), size=(b,), device=device
                    )

                if model_type == "toy":
                    images = sampler.p_sample_loop(
                        model,
                        shape=(b, channels, image_size, image_size),
                        clip_denoised=clip_denoised,
                        generator=generator,
                    )
                else:
                    if use_ddim:
                        images = diffusion.ddim_sample_loop(
                            model,
                            (b, channels, image_size, image_size),
                            clip_denoised=clip_denoised,
                            model_kwargs=model_kwargs,
                            device=device,
                            eta=ddim_eta,
                        )
                    else:
                        images = diffusion.p_sample_loop(
                            model,
                            (b, channels, image_size, image_size),
                            clip_denoised=clip_denoised,
                            model_kwargs=model_kwargs,
                            device=device,
                        )
                images = images.clamp(-1, 1)
                feats = extractor(images)
                if gen_stats is None:
                    gen_stats = RunningFeatureStats(dim=int(feats.shape[1]))
                gen_stats.update(feats)
                if save_grid_enabled and sum(batch.shape[0] for batch in grid_batches) < grid_num_images:
                    remaining = grid_num_images - sum(batch.shape[0] for batch in grid_batches)
                    grid_batches.append(images[:remaining].detach().cpu())
                if diagnostics_state is not None:
                    assigned = _assign_to_class_centroids(
                        feats.detach(),
                        diagnostics_state["centroids"],
                        diagnostics_state["class_ids"],
                    )
                    for class_idx in assigned.detach().cpu().tolist():
                        diagnostics_state["generated_class_counts"][int(class_idx)] += 1
                generated = gen_stats.n
                if progress is not None:
                    progress.update(int(b))
    finally:
        if progress is not None:
            progress.close()

    if gen_stats is None:
        raise RuntimeError("Failed to generate any samples for FID evaluation.")

    gen_mu, gen_cov = gen_stats.finalize()
    gen_mu = gen_mu.detach().cpu().to(torch.float64)
    gen_cov = gen_cov.detach().cpu().to(torch.float64)

    fid_value = frechet_distance(real_mu, real_cov, gen_mu, gen_cov)
    fid = float(fid_value.item()) if torch.is_tensor(fid_value) else float(fid_value)

    step = int(checkpoint.get("step", 0))
    result = {
        "fid": fid,
        "step": step,
        "num_real": num_real,
        "num_generated": num_generated,
        "split": split_used,
        "extractor": extractor_name,
        "weights": weights,
        "checkpoint_path": checkpoint_path,
    }

    step_path = os.path.join(eval_dir, f"fid_step_{step}.json")
    latest_path = os.path.join(eval_dir, "fid_latest.json")
    with open(step_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=True)
    with open(latest_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=True)

    grid_step_path = None
    grid_latest_path = None
    if grid_batches:
        grid_images = torch.cat(grid_batches, dim=0)
        grid_step_path = os.path.join(eval_dir, f"sample_grid_step_{step}.png")
        grid_latest_path = os.path.join(eval_dir, "sample_grid_latest.png")
        _save_sample_grid(grid_images, grid_step_path, nrow=grid_nrow)
        _save_sample_grid(grid_images, grid_latest_path, nrow=grid_nrow)

    coverage_step_path = None
    coverage_latest_path = None
    coverage_payload = None
    if diagnostics_state is not None:
        benchmark_counts = _get(cfg_data, "benchmark.class_counts")
        if isinstance(benchmark_counts, list) and len(benchmark_counts) == int(
            diagnostics_state["generated_class_counts"].shape[0]
        ):
            real_class_counts = [int(count) for count in benchmark_counts]
        else:
            real_class_counts = diagnostics_state["real_class_counts"].tolist()

        generated_class_counts = diagnostics_state["generated_class_counts"].tolist()
        real_total = max(sum(real_class_counts), 1)
        generated_total = max(sum(generated_class_counts), 1)
        real_class_fractions = [
            float(count) / float(real_total) for count in real_class_counts
        ]
        generated_class_fractions = [
            float(count) / float(generated_total) for count in generated_class_counts
        ]
        coverage_payload = {
            "step": step,
            "extractor": extractor_name,
            "class_order": class_order[: len(generated_class_counts)],
            "real_class_counts": real_class_counts,
            "generated_class_counts": generated_class_counts,
            "real_class_fractions": real_class_fractions,
            "generated_class_fractions": generated_class_fractions,
            "coverage_ratio": [
                (
                    float(generated_fraction) / float(real_fraction)
                    if float(real_fraction) > 0.0
                    else None
                )
                for generated_fraction, real_fraction in zip(
                    generated_class_fractions,
                    real_class_fractions,
                )
            ],
        }
        coverage_step_path = os.path.join(eval_dir, f"coverage_step_{step}.json")
        coverage_latest_path = os.path.join(eval_dir, "coverage_latest.json")
        with open(coverage_step_path, "w", encoding="utf-8") as f:
            json.dump(coverage_payload, f, indent=2, ensure_ascii=True)
        with open(coverage_latest_path, "w", encoding="utf-8") as f:
            json.dump(coverage_payload, f, indent=2, ensure_ascii=True)

    summary_step_payload = {
        "step": step,
        "fid": fid,
        "checkpoint_path": checkpoint_path,
        "fid_path": step_path,
        "real_stats_path": cache_path,
        "sample_grid_path": grid_step_path,
        "coverage_path": coverage_step_path,
    }
    summary_latest_payload = {
        "step": step,
        "fid": fid,
        "checkpoint_path": checkpoint_path,
        "fid_path": latest_path,
        "real_stats_path": cache_path,
        "sample_grid_path": grid_latest_path,
        "coverage_path": coverage_latest_path,
    }
    summary_step_path = os.path.join(eval_dir, f"summary_step_{step}.json")
    summary_latest_path = os.path.join(eval_dir, "summary_latest.json")
    with open(summary_step_path, "w", encoding="utf-8") as f:
        json.dump(summary_step_payload, f, indent=2, ensure_ascii=True)
    with open(summary_latest_path, "w", encoding="utf-8") as f:
        json.dump(summary_latest_payload, f, indent=2, ensure_ascii=True)

    if append_jsonl:
        metrics_path = os.path.join(run_dir, "metrics.jsonl")
        if os.path.isfile(metrics_path):
            with open(metrics_path, "a", encoding="utf-8") as f:
                record = {"step": step, "event": "eval/fid", "fid": fid}
                f.write(json.dumps(record, ensure_ascii=True) + "\n")

    return {
        "fid": fid,
        "run_dir": run_dir,
        "result_path": latest_path,
        "summary_path": summary_latest_path,
        "grid_path": grid_latest_path,
        "coverage_path": coverage_latest_path,
        "real_stats_path": cache_path,
    }
