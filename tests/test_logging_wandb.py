import json
import os
import sys
import types

from core.runner import train_from_config


def _read_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_runner_writes_jsonl_metrics(tmp_path):
    log_dir = tmp_path / "logs"
    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    cfg = {
        "run": {"device": "cpu", "seed": 0, "resume": None, "output_root": str(tmp_path / "runs")},
        "data": {"name": "synthetic", "channels": 1, "image_size": 8},
        "loader": {"batch_size": 4, "num_workers": 0, "pin_memory": False, "persistent_workers": False, "drop_last": True},
        "diffusion": {
            "alpha": 1.8,
            "beta": 0.2,
            "steps": 50,
            "time_spacing": "linear",
            "scale": "scale_preserving",
            "rescale_timesteps": True,
            "noise_mode": "pvn",
            "lploss": 2.0,
            "clamp_a": 5.0,
            "clamp_v": 5.0,
            "clamp_eps": 50.0,
        },
        "model": {"type": "toy"},
        "optim": {"name": "adam", "lr": 1e-3, "weight_decay": 0.0},
        "ema": {"enabled": False},
        "checkpoint": {"dir": str(ckpt_dir), "every_epochs": 0},
        "training": {"epochs": 1, "max_steps": 3, "grad_clip": 1.0, "use_labels": False},
        "logging": {"dir": str(log_dir), "every_steps": 1, "jsonl": True, "console": False},
        "wandb": {"enabled": False},
    }

    out = train_from_config(cfg)

    assert out["final_step"] == 3
    metrics_path = out["metrics_jsonl"]
    assert metrics_path is not None
    assert os.path.exists(metrics_path)

    rows = _read_jsonl(metrics_path)
    assert len(rows) == 3
    assert rows[-1]["step"] == 3
    assert "loss" in rows[-1]
    assert "lr" in rows[-1]
    assert "epoch" in rows[-1]


def test_runner_uses_wandb_when_enabled(tmp_path, monkeypatch):
    # Inject a dummy wandb module so tests do not require wandb or network.
    calls = {"init": [], "log": []}

    class DummyRun:
        def log(self, metrics, step=None):
            calls["log"].append((step, dict(metrics)))

        def finish(self):
            return None

    def init(**kwargs):
        calls["init"].append(dict(kwargs))
        return DummyRun()

    dummy = types.SimpleNamespace(init=init)

    monkeypatch.setitem(sys.modules, "wandb", dummy)

    log_dir = tmp_path / "logs"
    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    cfg = {
        "run": {"device": "cpu", "seed": 0, "resume": None, "output_root": str(tmp_path / "runs")},
        "data": {"name": "synthetic", "channels": 1, "image_size": 8},
        "loader": {"batch_size": 4, "num_workers": 0, "pin_memory": False, "persistent_workers": False, "drop_last": True},
        "diffusion": {
            "alpha": 1.8,
            "beta": 0.2,
            "steps": 30,
            "time_spacing": "linear",
            "scale": "scale_preserving",
            "rescale_timesteps": True,
            "noise_mode": "pvn",
            "lploss": 2.0,
            "clamp_a": 5.0,
            "clamp_v": 5.0,
            "clamp_eps": 50.0,
        },
        "model": {"type": "toy"},
        "optim": {"name": "adam", "lr": 1e-3, "weight_decay": 0.0},
        "ema": {"enabled": False},
        "checkpoint": {"dir": str(ckpt_dir), "every_epochs": 0},
        "training": {"epochs": 1, "max_steps": 2, "grad_clip": 1.0, "use_labels": False},
        "logging": {"dir": str(log_dir), "every_steps": 1, "jsonl": False, "console": False},
        "wandb": {"enabled": True, "project": "unit-test", "mode": "offline"},
    }

    out = train_from_config(cfg)
    assert out["final_step"] == 2

    # wandb.init called
    assert len(calls["init"]) == 1
    assert calls["init"][0]["project"] == "unit-test"

    # wandb logs called at least once
    assert len(calls["log"]) == 2
    assert calls["log"][-1][0] == 2  # step
    assert "loss" in calls["log"][-1][1]
