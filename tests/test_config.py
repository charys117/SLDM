import textwrap
import math
from pathlib import Path

from core.config import deep_update, load_config, load_toml


def test_load_toml_reads_file(tmp_path):
    config_path = tmp_path / "config.toml"
    config_path.write_text(
        "name = 'demo'\n"
        "device = 'cpu'\n"
        "[train]\n"
        "epochs = 5\n"
    )

    data = load_toml(str(config_path))

    assert data["name"] == "demo"
    assert data["device"] == "cpu"
    assert data["train"]["epochs"] == 5


def test_deep_update_merges_nested_dicts():
    base = {"a": {"b": 1, "c": 2}, "d": 3}
    updates = {"a": {"b": 10, "e": 5}, "d": 4, "f": 6}

    out = deep_update(base, updates)

    assert out is base
    assert base == {"a": {"b": 10, "c": 2, "e": 5}, "d": 4, "f": 6}


def test_load_config_applies_overrides(tmp_path):
    config_path = tmp_path / "config.toml"
    config_path.write_text(
        "name = 'demo'\n"
        "device = 'cpu'\n"
        "[train]\n"
        "epochs = 2\n"
        "[model]\n"
        "channel_mult = [1, 1]\n"
        "[ema]\n"
        "enabled = false\n"
    )

    overrides = [
        "training.lr=1e-4",
        "model.channel_mult=[1,2,2,2]",
        "run.device=cuda",
        "ema.enabled=true",
    ]

    data = load_config(str(config_path), overrides)

    assert data["name"] == "demo"
    assert math.isclose(data["training"]["lr"], 1e-4, rel_tol=0.0, abs_tol=1e-12)
    assert data["model"]["channel_mult"] == [1, 2, 2, 2]
    assert data["run"]["device"] == "cuda"
    assert data["ema"]["enabled"] is True


def test_load_config_and_apply_overrides(tmp_path):
    toml_path = tmp_path / "cfg.toml"
    toml_path.write_text(
        textwrap.dedent(
            """
            [run]
            device = "cpu"
            seed = 0

            [data]
            name = "mnist"
            root = "data/torchvision"

            [optim]
            name = "adamw"
            lr = 1e-4
            betas = [0.9, 0.999]
            """
        ).strip()
        + "\n"
    )

    cfg = load_config(
        str(toml_path),
        overrides=[
            "run.device=cuda",
            "optim.lr=0.001",
            "data.name=cifar10",
            "optim.betas=[0.5,0.6]",
            "ema.enabled=true",
        ],
    )

    assert cfg["run"]["device"] == "cuda"
    assert abs(cfg["optim"]["lr"] - 0.001) < 1e-12
    assert cfg["data"]["name"] == "cifar10"
    assert cfg["optim"]["betas"] == [0.5, 0.6]
    assert cfg["ema"]["enabled"] is True


def test_cifar10_lt_smoke_config_declares_benchmark():
    cfg_path = Path("config/cifar10_lt-smoke.toml")
    data = load_toml(str(cfg_path))

    assert data["benchmark"]["id"] == "cifar10_lt"
    assert data["benchmark"]["manifest_path"] == "data/cifar10_lt/manifest_v1.json"
    assert data["benchmark"]["class_counts"] == [5000, 2997, 1796, 1077, 645, 387, 232, 139, 83, 50]
    assert data["data"]["name"] == "cifar10_lt"
    assert data["model"]["type"] == "toy"
    assert data["eval"]["fid"]["real_stats_path"] == "data/cifar10_lt/fid_real_cifar10_lt_train_identity.pt"
    assert data["eval"]["diagnostics"]["save_grid"] is True
    assert data["eval"]["diagnostics"]["coverage"] is True


def test_cifar10_lt_pvn_config_declares_long_train_defaults():
    cfg_path = Path("config/cifar10-lt-pvn.toml")
    data = load_toml(str(cfg_path))

    assert data["run"]["name"] == "cifar10-lt-pvn"
    assert data["benchmark"]["id"] == "cifar10_lt"
    assert data["benchmark"]["manifest_path"] == "data/cifar10_lt/manifest_v1.json"
    assert data["data"]["name"] == "cifar10_lt"
    assert data["diffusion"]["noise_sampler"] == "pvn"
    assert data["diffusion"]["pvn_alpha"] == 1.8
    assert data["diffusion"]["pvn_beta"] == 0.0
    assert data["diffusion"]["pvn_mode"] == "elementwise_v"
    assert data["training"]["steps"] == 200000
    assert data["eval"]["real_split"] == "train"
    assert data["eval"]["num_generated"] == 5000
    assert data["eval"]["fid"]["real_stats_path"] == "data/cifar10_lt/fid_real_cifar10_lt_train_5000_inception_v3.pt"
