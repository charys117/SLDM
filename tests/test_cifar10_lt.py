import os
import collections
import pytest

from datasets.vision import _make_img_num_per_cls_cifar10, build_dataset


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
