import os
import collections
import pytest

from datasets.vision import _make_img_num_per_cls_cifar10, build_dataset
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
