import os
import torch

from core.runner import train_from_config
from training.checkpoint import load_checkpoint
from training.ema import EMA
from torch import nn


def test_train_from_config_saves_and_resumes(tmp_path):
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
        "ema": {"enabled": True, "rate": 0.9},
        "checkpoint": {"dir": str(ckpt_dir), "every_epochs": 1},
        "training": {"epochs": 1, "steps": 0, "grad_clip": 1.0, "use_labels": False},
    }

    out1 = train_from_config(cfg)
    assert os.path.exists(out1["final_checkpoint"])
    assert out1["final_step"] == 4

    # Resume for 1 more step
    cfg2 = dict(cfg)
    cfg2["run"] = dict(cfg["run"])
    cfg2["training"] = dict(cfg["training"])
    cfg2["run"]["resume"] = out1["final_checkpoint"]
    cfg2["training"]["steps"] = 5
    cfg2["training"]["epochs"] = 0

    out2 = train_from_config(cfg2)
    assert out2["final_step"] == 5
    assert os.path.exists(out2["final_checkpoint"])

    # Check that checkpoint contains EMA
    # Build a dummy model compatible with the toy type used by runner:
    # we don't have direct access here, so just load raw dict
    ckpt = torch.load(out2["final_checkpoint"], map_location="cpu")
    assert "ema" in ckpt, "Expected EMA state to be saved in checkpoint."
    assert "model" in ckpt
    assert "optimizer" in ckpt
