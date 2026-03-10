import json
import os

import pytest
import torch

import core.eval_fid as eval_module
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
        "training": {"epochs": 0, "steps": 2, "grad_clip": 1.0, "use_labels": False},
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


def test_eval_fid_writes_summary_grid_coverage_and_real_stats(tmp_path):
    cfg = {
        "run": {
            "device": "cpu",
            "seed": 0,
            "output_root": str(tmp_path / "runs"),
            "name": "fiddiag",
            "resume": "",
        },
        "data": {
            "name": "synthetic",
            "channels": 1,
            "image_size": 8,
            "output_range": "-1,1",
            "val_split": 0,
            "root": "",
            "num_samples": 32,
        },
        "loader": {
            "batch_size": 4,
            "num_workers": 0,
            "pin_memory": False,
            "persistent_workers": False,
            "drop_last": True,
        },
        "diffusion": {
            "alpha": 1.8,
            "beta": 0.2,
            "steps": 6,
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
        "checkpoint": {"every_steps": 0},
        "training": {"epochs": 0, "steps": 2, "grad_clip": 1.0, "use_labels": False},
        "logging": {"every_steps": 1, "jsonl": True, "console": False},
        "wandb": {"enabled": False},
        "eval": {
            "num_generated": 8,
            "num_real": 8,
            "batch_size": 4,
            "real_split": "train",
            "clip_denoised": True,
            "use_ema": False,
            "fid": {
                "feature_extractor": "identity",
                "cache_real_stats": False,
                "real_stats_path": str(tmp_path / "real_stats.pt"),
                "weights": None,
            },
            "diagnostics": {
                "save_grid": True,
                "grid_num_images": 8,
                "grid_nrow": 4,
                "coverage": True,
                "coverage_real_samples": 16,
            },
        },
    }

    out_train = train_from_config(cfg)
    out_eval = evaluate_fid_from_checkpoint(out_train["final_checkpoint"], cfg=cfg)

    assert os.path.exists(out_eval["result_path"])
    assert os.path.exists(out_eval["summary_path"])
    assert os.path.exists(out_eval["grid_path"])
    assert os.path.exists(out_eval["coverage_path"])
    assert os.path.exists(out_eval["real_stats_path"])

    with open(out_eval["summary_path"], "r", encoding="utf-8") as f:
        summary = json.load(f)
    assert summary["sample_grid_path"] == out_eval["grid_path"]
    assert summary["coverage_path"] == out_eval["coverage_path"]
    assert summary["real_stats_path"] == out_eval["real_stats_path"]
    assert summary["fid_path"] == out_eval["result_path"]

    step = int(out_train["final_step"])
    summary_step_path = os.path.join(out_train["run_dir"], "eval", f"summary_step_{step}.json")
    with open(summary_step_path, "r", encoding="utf-8") as f:
        summary_step = json.load(f)
    assert summary_step["fid_path"].endswith(f"fid_step_{step}.json")
    assert summary_step["sample_grid_path"].endswith(f"sample_grid_step_{step}.png")
    assert summary_step["coverage_path"].endswith(f"coverage_step_{step}.json")

    with open(out_eval["coverage_path"], "r", encoding="utf-8") as f:
        coverage = json.load(f)
    assert len(coverage["class_order"]) == 10
    assert len(coverage["generated_class_counts"]) == 10
    assert sum(coverage["generated_class_counts"]) == 8
    for ratio, generated_fraction, real_fraction in zip(
        coverage["coverage_ratio"],
        coverage["generated_class_fractions"],
        coverage["real_class_fractions"],
    ):
        if real_fraction > 0.0:
            assert ratio == pytest.approx(generated_fraction / real_fraction)
        else:
            assert ratio is None


@pytest.mark.parametrize(
    ("noise_mode", "alpha", "beta", "expected"),
    [
        ("gaussian", 2.0, 0.0, "gaussian"),
        ("pvn", 1.8, 0.2, "pvn"),
    ],
)
def test_eval_fid_respects_noise_mode(monkeypatch, tmp_path, noise_mode, alpha, beta, expected):
    used = {"gaussian": 0, "pvn": 0}

    class _StubSampler:
        def __init__(self, schedule, **_kwargs):
            self.schedule = schedule

        def p_sample_loop(self, _model, shape, **_kwargs):
            return torch.zeros(
                shape,
                device=self.schedule.gammas.device,
                dtype=self.schedule.gammas.dtype,
            )

    class _StubGaussianSampler(_StubSampler):
        def __init__(self, *args, **kwargs):
            used["gaussian"] += 1
            super().__init__(*args, **kwargs)

    class _StubPVNSampler(_StubSampler):
        def __init__(self, *args, **kwargs):
            used["pvn"] += 1
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(eval_module, "GaussianSampler", _StubGaussianSampler)
    monkeypatch.setattr(eval_module, "PVNSampler", _StubPVNSampler)

    cfg = {
        "run": {"device": "cpu", "seed": 0},
        "data": {
            "name": "synthetic",
            "channels": 1,
            "image_size": 8,
            "output_range": "-1,1",
            "val_split": 0,
            "root": "",
            "num_samples": 4,
        },
        "loader": {
            "batch_size": 2,
            "num_workers": 0,
            "pin_memory": False,
            "persistent_workers": False,
            "drop_last": True,
        },
        "diffusion": {
            "alpha": alpha,
            "beta": beta,
            "steps": 4,
            "time_spacing": "linear",
            "scale": "scale_preserving",
            "rescale_timesteps": True,
            "noise_mode": noise_mode,
            "lploss": 2.0,
            "clamp_a": 5.0,
            "clamp_v": 5.0,
            "clamp_eps": 50.0,
        },
        "model": {"type": "toy"},
        "eval": {
            "num_generated": 4,
            "num_real": 4,
            "batch_size": 2,
            "real_split": "train",
            "clip_denoised": True,
            "use_ema": False,
            "fid": {
                "feature_extractor": "identity",
                "cache_real_stats": False,
                "weights": None,
            },
        },
    }

    model = eval_module._build_model(cfg, device=torch.device("cpu"))
    ckpt_path = tmp_path / "ckpt.pt"
    torch.save({"model": model.state_dict(), "step": 0}, ckpt_path)

    out_eval = evaluate_fid_from_checkpoint(str(ckpt_path), cfg=cfg)
    assert out_eval["fid"] >= 0.0
    assert used[expected] == 1
    other = "pvn" if expected == "gaussian" else "gaussian"
    assert used[other] == 0
