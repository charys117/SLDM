import collections
import json
import os

import pytest
import torch
from PIL import Image

import core.eval_fid as eval_fid_module
from core.benchmark import prepare_benchmark_config
from core.config import load_config
from core.runner import train_from_config
from datasets.loaders import build_dataloaders
from datasets.vision import (
    _make_img_num_per_cls_cifar10,
    build_dataset,
    build_transforms,
)
from tools.build_cifar10_lt import (
    DEFAULT_CLASS_COUNTS,
    build_manifest_from_targets,
    select_long_tailed_indices,
)


def test_make_img_num_per_cls_exp_monotone():
    nums = _make_img_num_per_cls_cifar10(
        num_classes=10,
        img_max=5000,
        imbalance_factor=0.01,
        imbalance_type="exp",
    )
    assert len(nums) == 10
    assert nums[0] == 5000
    assert nums[-1] >= 1
    # should be non-increasing
    for a, b in zip(nums, nums[1:]):
        assert a >= b


def test_select_long_tailed_indices_is_deterministic():
    targets = []
    for class_idx, class_count in enumerate(DEFAULT_CLASS_COUNTS):
        targets.extend([class_idx] * (class_count + 3))

    indices_a, labels_a = select_long_tailed_indices(targets, class_counts=DEFAULT_CLASS_COUNTS, seed=7)
    indices_b, labels_b = select_long_tailed_indices(targets, class_counts=DEFAULT_CLASS_COUNTS, seed=7)
    indices_c, labels_c = select_long_tailed_indices(targets, class_counts=DEFAULT_CLASS_COUNTS, seed=8)

    assert indices_a == indices_b
    assert labels_a == labels_b
    assert indices_a != indices_c
    assert labels_a == labels_c
    assert len(indices_a) == sum(DEFAULT_CLASS_COUNTS)


def test_build_manifest_from_targets_records_expected_fields():
    targets = []
    for class_idx, class_count in enumerate(DEFAULT_CLASS_COUNTS):
        targets.extend([class_idx] * (class_count + 5))

    class_order = [f"class_{i}" for i in range(len(DEFAULT_CLASS_COUNTS))]
    manifest = build_manifest_from_targets(
        targets=targets,
        class_order=class_order,
        root="data/torchvision",
        seed=0,
        class_counts=DEFAULT_CLASS_COUNTS,
    )

    assert manifest["version"] == "v1"
    assert manifest["seed"] == 0
    assert manifest["source_dataset"]["name"] == "cifar10"
    assert manifest["source_dataset"]["split"] == "train"
    assert manifest["class_order"] == class_order
    assert manifest["class_counts"] == DEFAULT_CLASS_COUNTS
    assert len(manifest["selected_indices"]) == sum(DEFAULT_CLASS_COUNTS)
    assert len(manifest["selected_labels"]) == sum(DEFAULT_CLASS_COUNTS)
    assert [targets[index] for index in manifest["selected_indices"]] == manifest["selected_labels"]

    counts = collections.Counter(manifest["selected_labels"])
    assert [counts[i] for i in range(len(DEFAULT_CLASS_COUNTS))] == DEFAULT_CLASS_COUNTS


def test_build_dataset_cifar10_lt_smoke_if_data_present():
    root = "data/torchvision"
    cifar_dir = os.path.join(root, "cifar-10-batches-py")
    if not os.path.exists(cifar_dir):
        pytest.skip("CIFAR-10 data not found locally; skipping integration test.")

    ds_train = build_dataset(
        name="cifar10_lt",
        root=root,
        train=True,
        transform=None,
        download=False,
        imbalance_factor=0.01,
        imbalance_type="exp",
        seed=0,
    )
    ds_test = build_dataset(
        name="cifar10_lt",
        root=root,
        train=False,
        transform=None,
        download=False,
        imbalance_factor=0.01,
        imbalance_type="exp",
        seed=0,
    )

    # Train should be smaller than full CIFAR10 train (50000)
    assert len(ds_train) < 50000
    # Test should be full CIFAR10 test (10000)
    assert len(ds_test) == 10000

    # Check class imbalance exists in train
    cnt = collections.Counter(ds_train.targets)
    assert len(cnt) == 10
    counts = [cnt[i] for i in range(10)]
    assert counts[0] >= counts[-1]
    # with imb_factor=0.01, last class should be around 50 (int rounding); allow loose bound
    assert counts[-1] <= 200


def test_generated_manifest_matches_expected_cifar10_lt_counts_if_data_present(tmp_path):
    root = "data/torchvision"
    cifar_dir = os.path.join(root, "cifar-10-batches-py")
    if not os.path.exists(cifar_dir):
        pytest.skip("CIFAR-10 data not found locally; skipping manifest integration test.")

    from tools.build_cifar10_lt import build_manifest
    from torchvision import datasets as tv_datasets

    manifest = build_manifest(
        root=root,
        output_path=str(tmp_path / "manifest_test.json"),
        seed=0,
        download=False,
    )
    dataset = tv_datasets.CIFAR10(root=root, train=True, transform=None, download=False)

    assert manifest["class_counts"] == DEFAULT_CLASS_COUNTS
    assert manifest["class_order"] == [
        "airplane",
        "automobile",
        "bird",
        "cat",
        "deer",
        "dog",
        "frog",
        "horse",
        "ship",
        "truck",
    ]
    assert len(manifest["selected_indices"]) == sum(DEFAULT_CLASS_COUNTS)
    assert len(set(manifest["selected_indices"])) == len(manifest["selected_indices"])
    assert [dataset.targets[index] for index in manifest["selected_indices"]] == manifest["selected_labels"]


class _FakeCIFAR10:
    def __init__(self, train: bool, transform=None):
        self.transform = transform
        self.classes = [f"class_{idx}" for idx in range(10)]
        self.class_to_idx = {name: idx for idx, name in enumerate(self.classes)}
        self.targets = []
        repeats = 3 if train else 2
        for class_idx in range(10):
            self.targets.extend([class_idx] * repeats)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        label = int(self.targets[idx])
        image = Image.new("RGB", (32, 32), color=(label * 20, label * 20, label * 20))
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def _fake_cifar10_factory(*_args, train: bool, transform=None, **_kwargs):
    return _FakeCIFAR10(train=train, transform=transform)


def _write_manifest(path, *, indices, labels, class_counts=None):
    if class_counts is None:
        counts = collections.Counter(labels)
        class_counts = [counts.get(idx, 0) for idx in range(10)]

    payload = {
        "version": "v1",
        "seed": 0,
        "source_dataset": {"name": "cifar10", "split": "train"},
        "class_order": [f"class_{idx}" for idx in range(10)],
        "class_counts": list(class_counts),
        "selected_indices": list(indices),
        "selected_labels": list(labels),
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_build_dataset_cifar10_lt_uses_manifest_and_preserves_labels(monkeypatch, tmp_path):
    monkeypatch.setattr("datasets.vision.tv_datasets.CIFAR10", _fake_cifar10_factory)

    manifest_path = _write_manifest(
        tmp_path / "manifest.json",
        indices=[0, 3, 6, 9, 12, 15, 18, 21, 24, 27],
        labels=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        class_counts=[1] * 10,
    )
    transform = build_transforms(
        name="cifar10_lt",
        train=True,
        augment=False,
        output_range="-1,1",
    )

    dataset = build_dataset(
        name="cifar10_lt",
        root="unused",
        train=True,
        transform=transform,
        download=False,
        manifest_path=str(manifest_path),
    )

    image, label = dataset[0]
    assert len(dataset) == 10
    assert dataset.targets == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    assert dataset.manifest_path == str(manifest_path)
    assert dataset.class_counts == [1] * 10
    assert image.shape == (3, 32, 32)
    assert image.dtype == torch.float32
    assert isinstance(label, int)


def test_build_dataset_cifar10_lt_missing_manifest_fails_early(monkeypatch, tmp_path):
    monkeypatch.setattr("datasets.vision.tv_datasets.CIFAR10", _fake_cifar10_factory)

    with pytest.raises(FileNotFoundError, match="CIFAR10_LT manifest not found"):
        build_dataset(
            name="cifar10_lt",
            root="unused",
            train=True,
            transform=None,
            download=False,
            manifest_path=str(tmp_path / "missing.json"),
        )


def test_build_dataset_cifar10_lt_rejects_duplicate_manifest_indices(monkeypatch, tmp_path):
    monkeypatch.setattr("datasets.vision.tv_datasets.CIFAR10", _fake_cifar10_factory)

    manifest_path = _write_manifest(
        tmp_path / "manifest.json",
        indices=[0, 0, 6, 9, 12, 15, 18, 21, 24, 27],
        labels=[0, 0, 2, 3, 4, 5, 6, 7, 8, 9],
        class_counts=[2, 0, 1, 1, 1, 1, 1, 1, 1, 1],
    )

    with pytest.raises(ValueError, match="selected_indices must be unique"):
        build_dataset(
            name="cifar10_lt",
            root="unused",
            train=True,
            transform=None,
            download=False,
            manifest_path=str(manifest_path),
        )


def test_build_dataloaders_cifar10_lt_manifest_path_builds_train_and_test(monkeypatch, tmp_path):
    monkeypatch.setattr("datasets.vision.tv_datasets.CIFAR10", _fake_cifar10_factory)

    manifest_path = _write_manifest(
        tmp_path / "manifest.json",
        indices=[0, 3, 6, 9, 12, 15, 18, 21, 24, 27],
        labels=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        class_counts=[1] * 10,
    )

    loaders, meta = build_dataloaders(
        name="cifar10_lt",
        root="unused",
        batch_size=4,
        num_workers=0,
        seed=0,
        augment=False,
        download=False,
        pin_memory=False,
        persistent_workers=False,
        drop_last=False,
        manifest_path=str(manifest_path),
    )

    train_batch = next(iter(loaders["train"]))
    test_batch = next(iter(loaders["test"]))

    assert meta["resolution"] == 32
    assert len(loaders["train"].dataset) == 10
    assert len(loaders["test"].dataset) == 20
    assert train_batch[0].shape == (4, 3, 32, 32)
    assert train_batch[0].dtype == torch.float32
    assert train_batch[1].dtype == torch.long
    assert test_batch[0].shape == (4, 3, 32, 32)
    assert test_batch[1].dtype == torch.long


def test_runner_and_eval_forward_manifest_path(monkeypatch, tmp_path):
    captured = {"runner": None, "eval": None}
    manifest_path = _write_manifest(
        tmp_path / "manifest.json",
        indices=[0, 3, 6, 9, 12, 15, 18, 21, 24, 27],
        labels=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        class_counts=[1] * 10,
    )

    def _fake_build_dataloaders(*_args, **kwargs):
        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(
                torch.zeros(4, 1, 8, 8),
                torch.zeros(4, dtype=torch.long),
            ),
            batch_size=2,
            shuffle=False,
            num_workers=0,
        )
        caller = "eval" if kwargs.get("drop_last") is False else "runner"
        captured[caller] = kwargs.get("manifest_path")
        return {"train": loader, "test": loader}, {"channels": 1, "resolution": 8, "num_classes": 10}

    monkeypatch.setattr("core.runner.build_dataloaders", _fake_build_dataloaders)
    monkeypatch.setattr(eval_fid_module, "build_dataloaders", _fake_build_dataloaders)

    cfg = {
        "run": {
            "device": "cpu",
            "seed": 0,
            "output_root": str(tmp_path / "runs"),
            "name": "cifar10_lt_manifest",
            "resume": "",
        },
        "benchmark": {
            "id": "cifar10_lt",
            "manifest_path": str(manifest_path),
        },
        "data": {
            "name": "cifar10_lt",
            "root": "unused",
            "channels": 1,
            "image_size": 8,
            "output_range": "-1,1",
            "val_split": 0,
            "download": False,
            "manifest_path": str(manifest_path),
        },
        "loader": {
            "batch_size": 2,
            "num_workers": 0,
            "pin_memory": False,
            "persistent_workers": False,
            "drop_last": True,
        },
        "diffusion": {
            "alpha": 1.8,
            "beta": 0.2,
            "steps": 4,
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
        "training": {"epochs": 0, "steps": 1, "grad_clip": 1.0, "use_labels": False},
        "logging": {"every_steps": 1, "jsonl": False, "console": False},
        "wandb": {"enabled": False},
        "eval": {
            "num_generated": 2,
            "num_real": 2,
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

    out = train_from_config(cfg)
    real_loaders = eval_fid_module._build_real_loaders_from_cfg(cfg)

    assert out["final_step"] == 1
    assert captured["runner"] == str(manifest_path)
    assert captured["eval"] == str(manifest_path)
    assert "train" in real_loaders


def test_prepare_benchmark_config_populates_cifar10_lt_defaults(tmp_path):
    manifest_path = _write_manifest(
        tmp_path / "manifest.json",
        indices=[0, 3, 6, 9, 12, 15, 18, 21, 24, 27],
        labels=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        class_counts=[1] * 10,
    )
    cfg = {
        "benchmark": {
            "id": "cifar10_lt",
            "manifest_path": str(manifest_path),
        },
        "data": {"root": "unused"},
        "eval": {},
    }

    out = prepare_benchmark_config(cfg)

    assert out is not None
    assert out["id"] == "cifar10_lt"
    assert out["manifest_path"] == str(manifest_path)
    assert out["class_counts"] == [1] * 10
    assert out["real_split"] == "train"
    assert cfg["data"]["name"] == "cifar10_lt"
    assert cfg["data"]["manifest_path"] == str(manifest_path)
    assert cfg["benchmark"]["class_order"] == [f"class_{idx}" for idx in range(10)]
    assert cfg["eval"]["real_split"] == "train"


def test_prepare_benchmark_config_rejects_class_count_mismatch(tmp_path):
    manifest_path = _write_manifest(
        tmp_path / "manifest.json",
        indices=[0, 3, 6, 9, 12, 15, 18, 21, 24, 27],
        labels=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        class_counts=[1] * 10,
    )
    cfg = {
        "benchmark": {
            "id": "cifar10_lt",
            "manifest_path": str(manifest_path),
            "class_counts": [2] + [1] * 9,
        }
    }

    with pytest.raises(ValueError, match="benchmark.class_counts must match"):
        prepare_benchmark_config(cfg)


def test_prepare_benchmark_config_rejects_wrong_dataset_name(tmp_path):
    manifest_path = _write_manifest(
        tmp_path / "manifest.json",
        indices=[0, 3, 6, 9, 12, 15, 18, 21, 24, 27],
        labels=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        class_counts=[1] * 10,
    )
    cfg = {
        "benchmark": {"id": "cifar10_lt", "manifest_path": str(manifest_path)},
        "data": {"name": "cifar10"},
    }

    with pytest.raises(ValueError, match="requires data.name='cifar10_lt'"):
        prepare_benchmark_config(cfg)


def test_cifar10_lt_smoke_config_runs_train_to_eval_if_data_present(tmp_path, capsys):
    root = "data/torchvision"
    cifar_dir = os.path.join(root, "cifar-10-batches-py")
    if not os.path.exists(cifar_dir):
        pytest.skip("CIFAR-10 data not found locally; skipping smoke config integration test.")

    cfg = load_config(
        "config/cifar10_lt-smoke.toml",
        overrides=[
            f"run.output_root='{tmp_path / 'runs'}'",
            "run.add_suffix=false",
            "data.download=false",
            "eval.fid.weights=None",
            f"eval.fid.real_stats_path='{tmp_path / 'real_stats.pt'}'",
        ],
    )

    out = train_from_config(cfg)
    captured = capsys.readouterr()

    run_dir = os.path.join(str(tmp_path / "runs"), "cifar10_lt", "cifar10_lt-smoke")
    assert out["run_dir"] == run_dir
    assert out["checkpoint_dir"] == os.path.join(run_dir, "checkpoints")
    assert os.path.exists(out["final_checkpoint"])
    assert os.path.isdir(os.path.join(run_dir, "samples"))
    assert os.path.exists(os.path.join(run_dir, "eval", "fid_latest.json"))
    assert "EMA enabled but no EMA found in checkpoint." not in captured.out
