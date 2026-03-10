from __future__ import annotations

import os
import re
import secrets
from pathlib import Path

from core.benchmark import get_benchmark_id


def sanitize_segment(name: str) -> str:
    cleaned = name.strip()
    if not cleaned:
        return "run"
    sanitized = re.sub(r"[^A-Za-z0-9._-]", "-", cleaned)
    return sanitized or "run"


def random_suffix(n: int = 6) -> str:
    n_int = int(n)
    if n_int <= 0:
        return ""
    nbytes = (n_int + 1) // 2
    return secrets.token_hex(nbytes)[:n_int]


def resolve_run_id(cfg: dict, *, config_path: str | None) -> str:
    run_cfg = cfg.get("run", {})
    if isinstance(run_cfg, dict):
        run_id = run_cfg.get("id")
        if isinstance(run_id, str) and run_id.strip():
            return run_id
        run_name = run_cfg.get("name")
        add_suffix = run_cfg.get("add_suffix", True)
    else:
        run_name = None
        add_suffix = True

    benchmark_id = get_benchmark_id(cfg)
    benchmark_segment = sanitize_segment(benchmark_id) if benchmark_id else None

    if isinstance(run_name, str) and run_name.strip():
        base_name = run_name
    elif config_path:
        base_name = Path(config_path).stem
        if benchmark_segment and not base_name.startswith(benchmark_segment):
            base_name = f"{benchmark_segment}-{base_name}"
    elif benchmark_segment:
        base_name = benchmark_segment
    else:
        base_name = "run"

    base = sanitize_segment(base_name)
    if add_suffix is False:
        return base

    suffix = random_suffix()
    return f"{base}-{suffix}" if suffix else base


def infer_run_dir_from_resume(resume_path: str) -> tuple[str, str, str]:
    ckpt_dir = os.path.dirname(resume_path)
    if os.path.basename(ckpt_dir) == "checkpoints":
        run_dir = os.path.dirname(ckpt_dir)
    else:
        run_dir = ckpt_dir
    run_id = os.path.basename(run_dir)
    return run_id, run_dir, ckpt_dir


def resolve_run_dirs(cfg: dict, run_id: str) -> tuple[str, str]:
    output_root = None
    run_cfg = cfg.get("run", {})
    if isinstance(run_cfg, dict):
        output_root = run_cfg.get("output_root")

    if not output_root:
        logging_cfg = cfg.get("logging", {})
        if isinstance(logging_cfg, dict):
            output_root = logging_cfg.get("root")

    if not output_root:
        output_root = "runs"

    benchmark_id = get_benchmark_id(cfg)
    output_root_path = Path(str(output_root))
    if benchmark_id:
        benchmark_segment = sanitize_segment(benchmark_id)
        if output_root_path.name != benchmark_segment:
            output_root_path = output_root_path / benchmark_segment

    run_dir = os.path.join(str(output_root_path), run_id)
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    return run_dir, ckpt_dir
