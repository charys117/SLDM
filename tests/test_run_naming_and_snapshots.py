import json
import os
import textwrap

from core.config import load_config
from core.naming import resolve_run_dirs, resolve_run_id
from core.runner import train_from_config


def _read_jsonl(path: str):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def test_new_run_creates_run_dir_and_config_snapshots(tmp_path):
    cfg_path = tmp_path / "mnist_pvn.toml"
    cfg_path.write_text(
        textwrap.dedent(
            """
            [run]
            device = "cpu"
            seed = 0
            output_root = "RUNS"
            name = "mnist_pvn"
            resume = ""

            [data]
            name = "synthetic"
            channels = 1
            image_size = 8

            [loader]
            batch_size = 4
            num_workers = 0
            pin_memory = false
            persistent_workers = false
            drop_last = true

            [diffusion]
            alpha = 1.8
            beta = 0.2
            steps = 50
            time_spacing = "linear"
            scale = "scale_preserving"
            rescale_timesteps = true
            noise_mode = "pvn"
            lploss = 2.0
            clamp_a = 5.0
            clamp_v = 5.0
            clamp_eps = 50.0

            [model]
            type = "toy"

            [optim]
            name = "adam"
            lr = 1e-3
            weight_decay = 0.0

            [ema]
            enabled = false

            [checkpoint]
            every_steps = 0

            [training]
            epochs = 0
            steps = 2
            grad_clip = 1.0
            use_labels = false

            [logging]
            every_steps = 1
            jsonl = true
            console = false

            [wandb]
            enabled = false
            """
        ).replace("RUNS", str(tmp_path / "runs"))
    )

    cfg = load_config(str(cfg_path), overrides=["run.name=mnist_pvn"])
    out = train_from_config(cfg)

    assert out["final_step"] == 2
    assert "run_id" in out and out["run_id"].startswith("mnist_pvn-")
    assert len(out["run_id"].split("-")[-1]) == 6  # short suffix
    assert os.path.isdir(out["run_dir"])
    assert os.path.isdir(out["checkpoint_dir"])
    assert os.path.exists(os.path.join(out["run_dir"], "config.toml"))
    assert os.path.exists(os.path.join(out["run_dir"], "config.resolved.json"))
    assert os.path.exists(out["metrics_jsonl"])

    rows = _read_jsonl(out["metrics_jsonl"])
    assert len(rows) == 2
    assert rows[-1]["step"] == 2


def test_resume_keeps_same_run_dir_and_appends_metrics(tmp_path):
    cfg_path = tmp_path / "cfg.toml"
    cfg_path.write_text(
        textwrap.dedent(
            f"""
            [run]
            device = "cpu"
            seed = 0
            output_root = "{tmp_path / 'runs'}"
            name = "mnist_pvn"
            resume = ""

            [data]
            name = "synthetic"
            channels = 1
            image_size = 8

            [loader]
            batch_size = 4
            num_workers = 0
            pin_memory = false
            persistent_workers = false
            drop_last = true

            [diffusion]
            alpha = 1.8
            beta = 0.2
            steps = 30
            time_spacing = "linear"
            scale = "scale_preserving"
            rescale_timesteps = true
            noise_mode = "pvn"
            lploss = 2.0
            clamp_a = 5.0
            clamp_v = 5.0
            clamp_eps = 50.0

            [model]
            type = "toy"

            [optim]
            name = "adam"
            lr = 1e-3
            weight_decay = 0.0

            [ema]
            enabled = false

            [checkpoint]
            every_steps = 0

            [training]
            epochs = 0
            steps = 2
            grad_clip = 1.0
            use_labels = false

            [logging]
            every_steps = 1
            jsonl = true
            console = false

            [wandb]
            enabled = false
            """
        ).strip()
        + "\n"
    )

    cfg1 = load_config(str(cfg_path))
    out1 = train_from_config(cfg1)
    metrics_path = out1["metrics_jsonl"]
    rows1 = _read_jsonl(metrics_path)
    assert len(rows1) == 2

    # Resume to step 4
    cfg2 = load_config(str(cfg_path), overrides=[f"run.resume={out1['final_checkpoint']}", "training.steps=4"])
    out2 = train_from_config(cfg2)

    assert out2["run_dir"] == out1["run_dir"]
    assert out2["run_id"] == out1["run_id"]
    rows2 = _read_jsonl(out2["metrics_jsonl"])
    assert len(rows2) == 4
    assert rows2[-1]["step"] == 4


def test_benchmark_id_separates_run_dirs_and_default_names():
    cfg = {
        "benchmark": {"id": "cifar10_lt"},
        "data": {"name": "cifar10_lt"},
        "run": {"output_root": "runs", "add_suffix": False},
    }

    run_id = resolve_run_id(cfg, config_path="config/smoke.toml")
    run_dir, ckpt_dir = resolve_run_dirs(cfg, run_id)

    assert run_id == "cifar10_lt-smoke"
    assert run_dir == os.path.join("runs", "cifar10_lt", "cifar10_lt-smoke")
    assert ckpt_dir == os.path.join("runs", "cifar10_lt", "cifar10_lt-smoke", "checkpoints")
