import json
import os

from core.runner import train_from_config


def _read_jsonl(path: str):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def test_runner_scheduler_lr_and_resume(tmp_path):
    # Warmup=2, step_size=2, gamma=0.1, base lr=0.1
    # Expected lr per step:
    # 1 -> 0.05
    # 2 -> 0.1
    # 3 -> 0.1
    # 4 -> 0.1
    # 5 -> 0.01
    expected = {1: 0.05, 2: 0.1, 3: 0.1, 4: 0.1, 5: 0.01}

    cfg = {
        "run": {"device": "cpu", "seed": 0, "output_root": str(tmp_path / "runs"), "name": "schedtest", "resume": ""},
        "data": {"name": "synthetic", "channels": 1, "image_size": 8, "output_range": "-1,1", "val_split": 0, "root": ""},
        "loader": {"batch_size": 4, "num_workers": 0, "pin_memory": False, "persistent_workers": False, "drop_last": True},
        "diffusion": {
            "alpha": 1.8, "beta": 0.2,
            "steps": 10, "time_spacing": "linear", "scale": "scale_preserving",
            "rescale_timesteps": True, "noise_mode": "pvn", "lploss": 2.0,
            "clamp_a": 5.0, "clamp_v": 5.0, "clamp_eps": 50.0,
        },
        "model": {"type": "toy"},
        "optim": {
            "name": "adam",
            "lr": 0.1,
            "weight_decay": 0.0,
            "schedule": "steplr",
            "warmup": 2,
            "lr_step_size": 2,
            "lr_gamma": 0.1,
            "lr_steps": 0,
        },
        "ema": {"enabled": False},
        "checkpoint": {"every_steps": 0},
        "training": {"epochs": 1, "max_steps": 3, "grad_clip": 1.0, "use_labels": False},
        "logging": {"every_steps": 1, "jsonl": True, "console": False},
        "wandb": {"enabled": False},
        "eval": {"enabled": False},
    }

    out1 = train_from_config(cfg)
    assert out1["final_step"] == 3
    assert os.path.exists(out1["metrics_jsonl"])

    rows1 = _read_jsonl(out1["metrics_jsonl"])
    # capture lr rows by step
    lr_by_step = {r["step"]: r["lr"] for r in rows1 if "lr" in r}

    assert abs(lr_by_step[1] - expected[1]) < 1e-12
    assert abs(lr_by_step[2] - expected[2]) < 1e-12
    assert abs(lr_by_step[3] - expected[3]) < 1e-12

    # Resume to step 5
    cfg2 = dict(cfg)
    cfg2["run"] = dict(cfg["run"])
    cfg2["training"] = dict(cfg["training"])
    cfg2["run"]["resume"] = out1["final_checkpoint"]
    cfg2["training"]["max_steps"] = 5

    out2 = train_from_config(cfg2)
    assert out2["final_step"] == 5
    assert out2["run_dir"] == out1["run_dir"]  # resume stays in same run_dir

    rows2 = _read_jsonl(out2["metrics_jsonl"])
    lr_by_step2 = {r["step"]: r["lr"] for r in rows2 if "lr" in r}

    assert abs(lr_by_step2[4] - expected[4]) < 1e-12
    assert abs(lr_by_step2[5] - expected[5]) < 1e-12
