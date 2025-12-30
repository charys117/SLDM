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


def test_train_time_fid_eval_logs_to_metrics_jsonl(tmp_path):
    cfg = {
        "run": {"device": "cpu", "seed": 0, "output_root": str(tmp_path / "runs"), "name": "evallog", "resume": ""},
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
            "enabled": True,
            "every_steps": 2,      # trigger eval at step 2
            "every_epochs": 0,
            "at_end": False,
            "num_generated": 8,
            "num_real": 8,
            "batch_size": 4,
            "real_split": "train",
            "clip_denoised": True,
            "use_ema": True,
            "fid": {"feature_extractor": "identity", "weights": None, "cache_real_stats": False},
        },
    }

    out = train_from_config(cfg)

    assert out["final_step"] == 2
    assert os.path.exists(out["metrics_jsonl"])
    rows = _read_jsonl(out["metrics_jsonl"])

    # should contain at least one row with fid
    fid_rows = [r for r in rows if "fid" in r]
    assert len(fid_rows) >= 1
    assert fid_rows[-1]["step"] == 2
    assert fid_rows[-1]["fid"] >= 0.0

    # eval json should exist under run_dir/eval/
    eval_dir = os.path.join(out["run_dir"], "eval")
    assert os.path.isdir(eval_dir)
    # at least one file created by eval
    assert any(name.startswith("fid_") or "fid" in name for name in os.listdir(eval_dir))

def test_at_end_does_not_duplicate_with_every_epochs(tmp_path):
    cfg = {
        "run": {"device": "cpu", "seed": 0, "output_root": str(tmp_path / "runs"), "name": "evallog2", "resume": ""},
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
            "enabled": True,
            "every_steps": 0,       # disable step-based eval
            "every_epochs": 1,      # triggers at epoch 1 end
            "at_end": True,         # would also trigger at end -> should NOT duplicate
            "num_generated": 8,
            "num_real": 8,
            "batch_size": 4,
            "real_split": "train",
            "clip_denoised": True,
            "use_ema": True,
            "fid": {"feature_extractor": "identity", "weights": None, "cache_real_stats": False},
        },
    }

    out = train_from_config(cfg)
    assert out["final_step"] == 2

    rows = _read_jsonl(out["metrics_jsonl"])
    fid_rows = [r for r in rows if "fid" in r]

    # Critical: should only evaluate ONCE at the final step (not twice)
    assert len(fid_rows) == 1
    assert fid_rows[0]["step"] == out["final_step"]
    assert fid_rows[0]["fid"] >= 0.0

    # Optional: ensure only one eval checkpoint exists
    ckpt_files = os.listdir(out["checkpoint_dir"])
    eval_ckpts = [f for f in ckpt_files if f.startswith("eval_") and f.endswith(".pt")]
    assert len(eval_ckpts) == 1