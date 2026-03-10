import torch
from torch.utils.data import DataLoader, random_split

from .vision import build_dataset, build_transforms, dataset_meta


def split_dataset(dataset, val_split: int, seed: int):
    """Split a dataset into train and validation subsets."""
    if val_split <= 0:
        return dataset, None

    total = len(dataset)
    if val_split >= total:
        raise ValueError("val_split must be less than dataset length.")

    lengths = [total - val_split, val_split]
    generator = torch.Generator().manual_seed(seed)
    train_ds, val_ds = random_split(dataset, lengths, generator=generator)
    return train_ds, val_ds


def make_loader(
    dataset,
    batch_size,
    shuffle,
    num_workers,
    pin_memory,
    persistent_workers,
    drop_last,
):
    """Create a DataLoader with sensible defaults."""
    if num_workers == 0:
        persistent_workers = False

    return DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        drop_last=drop_last,
    )


def make_loaders(
    train_ds,
    val_ds,
    test_ds,
    batch_size,
    num_workers,
    pin_memory,
    persistent_workers,
    drop_last,
):
    """Build DataLoaders for train/val/test splits."""
    loaders = {}

    if train_ds is not None:
        loaders["train"] = make_loader(
            dataset=train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
            drop_last=drop_last,
        )

    if val_ds is not None:
        loaders["val"] = make_loader(
            dataset=val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
            drop_last=False,
        )

    if test_ds is not None:
        loaders["test"] = make_loader(
            dataset=test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
            drop_last=False,
        )

    return loaders


def build_dataloaders(
    name: str,
    root: str,
    batch_size: int,
    num_workers: int,
    val_split: int = 0,
    seed: int = 0,
    augment: bool = True,
    output_range: str = "-1,1",
    image_size: int | None = None,
    download: bool = True,
    pin_memory: bool = True,
    persistent_workers: bool = True,
    drop_last: bool = True,
    manifest_path: str | None = None,
    imbalance_factor: float | None = None,
    imbalance_type: str = "exp",
):
    """Construct train/val/test dataloaders and return them with dataset metadata."""
    train_transform = build_transforms(
        name=name,
        train=True,
        augment=augment,
        output_range=output_range,
        image_size=image_size,
    )
    test_transform = build_transforms(
        name=name,
        train=False,
        augment=False,
        output_range=output_range,
        image_size=image_size,
    )

    ds_train_full = build_dataset(
        name=name,
        root=root,
        train=True,
        transform=train_transform,
        download=download,
        manifest_path=manifest_path,
        imbalance_factor=imbalance_factor,
        imbalance_type=imbalance_type,
        seed=seed,
    )
    ds_test = build_dataset(
        name=name,
        root=root,
        train=False,
        transform=test_transform,
        download=download,
        manifest_path=manifest_path,
        imbalance_factor=None,
        seed=seed,
    )

    train_ds, val_ds = split_dataset(ds_train_full, val_split=val_split, seed=seed)

    loaders = make_loaders(
        train_ds=train_ds,
        val_ds=val_ds,
        test_ds=ds_test,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        drop_last=drop_last,
    )

    meta = dataset_meta(name)
    if image_size is not None:
        meta = dict(meta)
        meta["resolution"] = int(image_size)
    return loaders, meta
