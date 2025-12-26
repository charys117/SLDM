import os
import json

from core.runner import train_from_config
from core.eval_fid import evaluate_fid_from_checkpoint


def test_eval_fid_identity_extractor_smoke(tmp_path):
    cfg = {
        "run": {"device": "cpu", "seed": 0, "output_root": str(tmp_path / "runs"), "name": "fidtest", "resume": ""},
        "data": {"name": "synthetic", "channels": 1, "image_size": 8, "output_range": "-1,1", "val_split": 0, "root": ""},
        "loader": {"batch_size": 4, "num_workers": 0, "pin_memory": False, "persistent_workers": False, "drop_last": True},
        "diffusion": {
            "alpha": 1.8, "beta": 0.2,
            "steps": 10, "time_spacing": "linear", "scale": "scale_preserving",
            "rescale_timesteps": True, "noise_mode": "pvn", "lploss": 2.0,
            "clamp_a": 5.0, "clamp_v": 5.0, "clamp_eps": 50.0,
        },
        "model": {"type": "toy"},
        "optim": {"name": "adam", "lr": 1e-3, "weight_decay": 0.0},
        "ema": {"enabled": True, "rate": 0.9},
        "checkpoint": {"every_steps": 0},
        "training": {"epochs": 1, "max_steps": 2, "grad_clip": 1.0, "use_labels": False},
        "logging": {"every_steps": 1, "jsonl": True, "console": False},
        "wandb": {"enabled": False},
        "eval": {
            "num_generated": 8,
            "num_real": 8,
            "batch_size": 4,
            "real_split": "train",
            "clip_denoised": True,
            "use_ema": True,
            "fid": {"feature_extractor": "identity", "cache_real_stats": True, "weights": None},
        },
    }

    out_train = train_from_config(cfg)
    ckpt_path = out_train["final_checkpoint"]
    assert os.path.exists(ckpt_path)

    out_eval = evaluate_fid_from_checkpoint(ckpt_path, cfg=cfg)
    assert "fid" in out_eval
    assert out_eval["fid"] >= 0.0
    assert os.path.exists(out_eval["result_path"])

    with open(out_eval["result_path"], "r", encoding="utf-8") as f:
        payload = json.load(f)
    assert "fid" in payload
