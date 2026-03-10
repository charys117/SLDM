from __future__ import annotations

from typing import Any
from pathlib import Path

from datasets.vision import DEFAULT_CIFAR10_LT_MANIFEST, load_cifar10_lt_manifest


def _ensure_section(cfg: dict, key: str) -> dict:
    section = cfg.get(key)
    if not isinstance(section, dict):
        section = {}
        cfg[key] = section
    return section


def _sanitize_segment(value: Any) -> str:
    text = "".join(ch if str(ch).isalnum() or ch in "._-" else "-" for ch in str(value))
    return text or "value"


def _default_real_stats_path(manifest: dict, eval_cfg: dict) -> str:
    fid_cfg = _ensure_section(eval_cfg, "fid")
    extractor_name = fid_cfg.get("feature_extractor", "inception_v3")
    real_split = str(eval_cfg.get("real_split", "train"))
    num_real = eval_cfg.get("num_real")
    if num_real is None:
        num_real = eval_cfg.get("num_generated", "auto")
    version = manifest.get("version", "v1")
    base_dir = Path(str(manifest["manifest_path"])).parent
    filename = (
        f"fid_real_cifar10_lt_{_sanitize_segment(real_split)}_"
        f"{_sanitize_segment(num_real)}_{_sanitize_segment(extractor_name)}_"
        f"{_sanitize_segment(version)}.pt"
    )
    return str(base_dir / filename)


def get_benchmark_id(cfg: dict) -> str | None:
    benchmark_cfg = cfg.get("benchmark", {})
    candidate = benchmark_cfg.get("id") if isinstance(benchmark_cfg, dict) else None
    if candidate is None:
        candidate = cfg.get("benchmark_id")
    if candidate is None:
        data_cfg = cfg.get("data", {})
        if isinstance(data_cfg, dict) and data_cfg.get("name") == "cifar10_lt":
            candidate = "cifar10_lt"

    if candidate is None:
        return None
    text = str(candidate).strip()
    return text or None


def prepare_benchmark_config(cfg: dict) -> dict | None:
    benchmark_id = get_benchmark_id(cfg)
    if benchmark_id is None:
        return None

    benchmark_cfg = _ensure_section(cfg, "benchmark")
    benchmark_cfg["id"] = benchmark_id
    if benchmark_id != "cifar10_lt":
        return {"id": benchmark_id}

    data_cfg = _ensure_section(cfg, "data")
    data_name = data_cfg.get("name")
    if data_name not in (None, "cifar10_lt"):
        raise ValueError("benchmark.id='cifar10_lt' requires data.name='cifar10_lt'.")
    data_cfg["name"] = "cifar10_lt"

    manifest_path = (
        benchmark_cfg.get("manifest_path")
        or data_cfg.get("manifest_path")
        or DEFAULT_CIFAR10_LT_MANIFEST
    )
    manifest = load_cifar10_lt_manifest(manifest_path)

    manifest_counts = [int(count) for count in manifest["class_counts"]]
    raw_counts = benchmark_cfg.get("class_counts")
    if raw_counts is None:
        raw_counts = data_cfg.get("class_counts")
    if raw_counts is None:
        class_counts = manifest_counts
    else:
        class_counts = [int(count) for count in raw_counts]
        if class_counts != manifest_counts:
            raise ValueError(
                "benchmark.class_counts must match the CIFAR10_LT manifest class_counts."
            )

    benchmark_cfg["manifest_path"] = manifest["manifest_path"]
    benchmark_cfg["class_counts"] = class_counts
    benchmark_cfg["class_order"] = list(manifest["class_order"])
    benchmark_cfg["source_dataset"] = dict(manifest["source_dataset"])

    data_cfg["manifest_path"] = manifest["manifest_path"]
    data_cfg["class_counts"] = class_counts

    eval_cfg = _ensure_section(cfg, "eval")
    real_split = benchmark_cfg.get("real_split")
    if real_split is None:
        real_split = eval_cfg.get("real_split", "train")
    real_split = str(real_split)
    benchmark_cfg["real_split"] = real_split
    eval_cfg["real_split"] = real_split

    fid_cfg = _ensure_section(eval_cfg, "fid")
    if not fid_cfg.get("real_stats_path"):
        fid_cfg["real_stats_path"] = _default_real_stats_path(manifest, eval_cfg)

    grid_cfg = _ensure_section(eval_cfg, "grid")
    if "enabled" not in grid_cfg:
        grid_cfg["enabled"] = True
    if "num_images" not in grid_cfg:
        grid_cfg["num_images"] = min(int(eval_cfg.get("num_generated", 64) or 64), 64)
    if "nrow" not in grid_cfg:
        grid_cfg["nrow"] = min(8, max(1, int(grid_cfg["num_images"])))

    diagnostics_cfg = _ensure_section(eval_cfg, "diagnostics")
    if "enabled" not in diagnostics_cfg:
        diagnostics_cfg["enabled"] = True

    return {
        "id": benchmark_id,
        "manifest_path": manifest["manifest_path"],
        "class_counts": class_counts,
        "real_split": real_split,
        "real_stats_path": fid_cfg["real_stats_path"],
    }
