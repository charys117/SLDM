from __future__ import annotations

import json
import os
from typing import Any

import torch

try:
    import numpy as np
except Exception:  # pragma: no cover - optional dependency
    np = None


class BaseLogger:
    def log(self, metrics: dict, step: int) -> None:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError


class NoOpLogger(BaseLogger):
    def log(self, metrics: dict, step: int) -> None:
        return None

    def close(self) -> None:
        return None


class JSONLLogger(BaseLogger):
    def __init__(self, path: str, mode: str = "w", flush: bool = True) -> None:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._file = open(path, mode, encoding="utf-8")
        self._flush = flush

    def _normalize_value(self, value: Any) -> Any:
        if torch.is_tensor(value) and value.dim() == 0:
            return float(value.item())
        if np is not None and isinstance(value, np.generic):
            return float(value)
        return value

    def log(self, metrics: dict, step: int) -> None:
        record = {k: self._normalize_value(v) for k, v in metrics.items()}
        record["step"] = step
        self._file.write(json.dumps(record, ensure_ascii=True) + "\n")
        if self._flush:
            self._file.flush()

    def close(self) -> None:
        self._file.close()


class ConsoleLogger(BaseLogger):
    def __init__(self, every: int = 1) -> None:
        self._every = int(every)

    def log(self, metrics: dict, step: int) -> None:
        if self._every > 1 and step % self._every != 0:
            return
        parts = [f"step={step}"]
        for key, value in metrics.items():
            if key == "step":
                continue
            parts.append(f"{key}={value}")
        print(" ".join(parts))

    def close(self) -> None:
        return None


class WandbLogger(BaseLogger):
    def __init__(
        self,
        *,
        project: str,
        entity: str | None = None,
        name: str | None = None,
        dir: str | None = None,
        mode: str | None = None,
        config: dict | None = None,
        tags: list[str] | None = None,
        group: str | None = None,
    ) -> None:
        import wandb

        self._run = wandb.init(
            project=project,
            entity=entity,
            name=name,
            dir=dir,
            mode=mode,
            config=config,
            tags=tags,
            group=group,
        )

    def log(self, metrics: dict, step: int) -> None:
        self._run.log(metrics, step=step)

    def close(self) -> None:
        if self._run is not None:
            self._run.finish()


class MultiLogger(BaseLogger):
    def __init__(self, loggers: list[BaseLogger]) -> None:
        self._loggers = loggers

    def log(self, metrics: dict, step: int) -> None:
        for logger in self._loggers:
            logger.log(metrics, step)

    def close(self) -> None:
        for logger in self._loggers:
            logger.close()


def _section(cfg: dict, key: str) -> dict:
    section = cfg.get(key, {})
    return section if isinstance(section, dict) else {}


def build_logger(cfg: dict, *, resume: bool) -> tuple[BaseLogger, int, str | None]:
    logging_cfg = _section(cfg, "logging")
    wandb_cfg = _section(cfg, "wandb")
    checkpoint_cfg = _section(cfg, "checkpoint")

    log_dir = logging_cfg.get("dir")
    if log_dir is None:
        log_dir = checkpoint_cfg.get("dir", "runs")
    if log_dir is None:
        log_dir = "runs"
    log_dir = str(log_dir)

    raw_every = logging_cfg.get("every_steps", 1)
    every_steps = int(raw_every) if raw_every is not None else 1
    jsonl_enabled = bool(logging_cfg.get("jsonl", True))
    console_enabled = bool(logging_cfg.get("console", False))
    jsonl_path = os.path.join(log_dir, "metrics.jsonl") if jsonl_enabled else None
    mode = "a" if resume else "w"

    loggers: list[BaseLogger] = []
    if jsonl_enabled and jsonl_path is not None:
        loggers.append(JSONLLogger(jsonl_path, mode=mode))
    if console_enabled:
        loggers.append(ConsoleLogger())
    if bool(wandb_cfg.get("enabled", False)):
        project = wandb_cfg.get("project")
        if not project:
            raise ValueError("wandb.project is required when wandb.enabled is True")
        name = wandb_cfg.get("name")
        if not name:
            name = _section(cfg, "run").get("id")
        wandb_dir = wandb_cfg.get("dir")
        if not wandb_dir:
            wandb_dir = log_dir
        loggers.append(
            WandbLogger(
                project=project,
                entity=wandb_cfg.get("entity"),
                name=name,
                dir=wandb_dir,
                mode=wandb_cfg.get("mode"),
                config=cfg,
                tags=wandb_cfg.get("tags"),
                group=wandb_cfg.get("group"),
            )
        )

    if not loggers:
        return NoOpLogger(), every_steps, None
    return MultiLogger(loggers), every_steps, jsonl_path
