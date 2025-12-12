import torch
from torch.utils.data import TensorDataset

from datasets.loaders import split_dataset, make_loader, make_loaders


def test_split_dataset_deterministic_and_disjoint():
    # Dummy dataset of length 100
    x = torch.arange(100).float().unsqueeze(1)
    y = torch.arange(100).long()
    ds = TensorDataset(x, y)

    train1, val1 = split_dataset(ds, val_split=20, seed=123)
    train2, val2 = split_dataset(ds, val_split=20, seed=123)

    assert len(train1) == 80 and len(val1) == 20
    assert len(train2) == 80 and len(val2) == 20

    # Subset indices should match for deterministic split
    idx_train1 = list(train1.indices)
    idx_val1 = list(val1.indices)
    idx_train2 = list(train2.indices)
    idx_val2 = list(val2.indices)

    assert idx_train1 == idx_train2
    assert idx_val1 == idx_val2

    # Disjoint
    assert set(idx_train1).isdisjoint(set(idx_val1))


def test_make_loader_shapes():
    x = torch.randn(64, 3, 32, 32)
    y = torch.randint(0, 10, (64,))
    ds = TensorDataset(x, y)

    loader = make_loader(
        ds,
        batch_size=16,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        persistent_workers=False,
        drop_last=False,
    )

    xb, yb = next(iter(loader))
    assert xb.shape == (16, 3, 32, 32)
    assert yb.shape == (16,)


def test_make_loaders_returns_expected_keys():
    x = torch.randn(32, 1, 28, 28)
    y = torch.randint(0, 10, (32,))
    train_ds = TensorDataset(x, y)
    val_ds = TensorDataset(x, y)

    loaders = make_loaders(
        train_ds=train_ds,
        val_ds=val_ds,
        test_ds=None,
        batch_size=8,
        num_workers=0,
        pin_memory=False,
        persistent_workers=False,
        drop_last=True,
    )

    assert "train" in loaders
    assert "val" in loaders
    assert "test" not in loaders
