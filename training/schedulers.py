from __future__ import annotations

from typing import Any

import torch


class WarmupStepLR:
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        warmup_steps: int = 0,
        step_size: int = 0,
        gamma: float = 1.0,
        total_steps: int | None = None,
    ) -> None:
        self.optimizer = optimizer
        self.base_lrs = [group["lr"] for group in optimizer.param_groups]
        self.warmup_steps = int(warmup_steps)
        self.step_size = int(step_size)
        self.gamma = float(gamma)
        self.total_steps = None if total_steps is None else int(total_steps)
        self.last_step = 0

    def _lr_mult(self, step: int) -> float:
        if step < 1:
            step = 1
        if self.total_steps is not None:
            step = min(step, self.total_steps)
        if self.warmup_steps > 0 and step <= self.warmup_steps:
            return step / self.warmup_steps
        if self.step_size <= 0:
            return 1.0
        s = step - self.warmup_steps
        n_decays = (s - 1) // self.step_size
        return self.gamma ** n_decays

    def step(self, step: int) -> None:
        mult = self._lr_mult(step)
        for base_lr, group in zip(self.base_lrs, self.optimizer.param_groups):
            group["lr"] = float(base_lr) * float(mult)
        self.last_step = int(step)

    def get_last_lr(self) -> list[float]:
        return [float(group["lr"]) for group in self.optimizer.param_groups]

    def state_dict(self) -> dict[str, Any]:
        return {
            "last_step": int(self.last_step),
            "base_lrs": list(self.base_lrs),
            "warmup_steps": int(self.warmup_steps),
            "step_size": int(self.step_size),
            "gamma": float(self.gamma),
            "total_steps": self.total_steps,
        }

    def load_state_dict(self, state: dict) -> None:
        self.last_step = int(state.get("last_step", 0))
        if "base_lrs" in state:
            self.base_lrs = list(state["base_lrs"])
        if "warmup_steps" in state:
            self.warmup_steps = int(state["warmup_steps"])
        if "step_size" in state:
            self.step_size = int(state["step_size"])
        if "gamma" in state:
            self.gamma = float(state["gamma"])
        if "total_steps" in state:
            total_steps = state["total_steps"]
            self.total_steps = None if total_steps is None else int(total_steps)
        if self.last_step > 0:
            self.step(self.last_step)


def build_scheduler(cfg: dict, optimizer):
    optim_cfg = cfg.get("optim") if isinstance(cfg, dict) else None
    optim_cfg = optim_cfg if isinstance(optim_cfg, dict) else {}
    schedule = optim_cfg.get("schedule")
    if schedule is None:
        return None
    schedule_name = str(schedule).strip()
    if schedule_name == "" or schedule_name.lower() == "none":
        return None
    if schedule_name.lower() == "steplr":
        warmup_steps = int(optim_cfg.get("warmup", 0) or 0)
        step_size = int(optim_cfg.get("lr_step_size", 0) or 0)
        gamma = float(optim_cfg.get("lr_gamma", 1.0))
        total_steps = optim_cfg.get("lr_steps", None)
        total_steps = (
            None
            if total_steps in (None, 0, "0")
            else int(total_steps)
        )
        return WarmupStepLR(
            optimizer,
            warmup_steps=warmup_steps,
            step_size=step_size,
            gamma=gamma,
            total_steps=total_steps,
        )
    raise ValueError(f"Unknown schedule: {schedule}")
