import json
from pathlib import Path

import torch
import torchvision.transforms as T
from torchvision import datasets as tv_datasets


DEFAULT_CIFAR10_LT_MANIFEST = "data/cifar10_lt/manifest_v1.json"


def _canonical_name(name: str) -> str:
    aliases = {
        "cifar10_lt": "cifar10",
    }
    name = name.lower()
    return aliases.get(name, name)


def _make_img_num_per_cls_cifar10(
    *,
    num_classes: int,
    img_max: int,
    imbalance_factor: float,
    imbalance_type: str,
) -> list[int]:
    imbalance_type = str(imbalance_type).lower()
    if imbalance_type not in {"exp", "step"}:
        raise ValueError(f"Unsupported imbalance_type: {imbalance_type}")

    img_num_per_cls: list[int] = []
    if imbalance_type == "exp":
        if num_classes <= 1:
            img_num_per_cls = [max(1, int(img_max))]
        else:
            for cls_idx in range(num_classes):
                exponent = cls_idx / (num_classes - 1)
                img_num = int(img_max * (imbalance_factor ** exponent))
                img_num_per_cls.append(max(1, img_num))
    else:  # step
        half = num_classes // 2
        for cls_idx in range(num_classes):
            img_num = int(img_max) if cls_idx < half else int(img_max * imbalance_factor)
            img_num_per_cls.append(max(1, img_num))

    if len(img_num_per_cls) != num_classes:
        raise RuntimeError("Failed to compute img_num_per_cls with expected length.")
    return img_num_per_cls


def _make_long_tailed_indices(
    targets: list[int] | torch.Tensor,
    *,
    num_classes: int,
    img_num_per_cls: list[int],
    seed: int,
) -> list[int]:
    if len(img_num_per_cls) != num_classes:
        raise ValueError("img_num_per_cls length must equal num_classes.")

    targets_tensor = torch.as_tensor(targets, dtype=torch.long)
    generator = torch.Generator().manual_seed(int(seed))

    selected: list[int] = []
    for class_idx in range(num_classes):
        class_indices = torch.nonzero(
            targets_tensor == int(class_idx), as_tuple=False
        ).view(-1)
        need = int(img_num_per_cls[class_idx])
        have = int(class_indices.numel())
        if need > have:
            raise ValueError(
                f"Class {class_idx} has only {have} samples, requested {need}."
            )
        perm = torch.randperm(have, generator=generator)
        chosen = class_indices[perm[:need]]
        selected.extend(chosen.tolist())

    if selected:
        perm_all = torch.randperm(len(selected), generator=generator)
        selected = [selected[i] for i in perm_all.tolist()]
    return selected


class SubsetWithTargets(torch.utils.data.Dataset):
    def __init__(self, dataset: torch.utils.data.Dataset, indices: list[int] | torch.Tensor):
        self.dataset = dataset
        if torch.is_tensor(indices):
            indices_list = indices.tolist()
        else:
            indices_list = list(indices)
        self.indices = [int(i) for i in indices_list]

        base_targets = getattr(dataset, "targets", None)
        if base_targets is None:
            raise AttributeError("Base dataset must expose a .targets attribute.")
        if torch.is_tensor(base_targets):
            base_targets_list = base_targets.tolist()
        else:
            base_targets_list = list(base_targets)
        self.targets = [int(base_targets_list[i]) for i in self.indices]

        if hasattr(dataset, "classes"):
            self.classes = dataset.classes
        if hasattr(dataset, "class_to_idx"):
            self.class_to_idx = dataset.class_to_idx

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        return self.dataset[self.indices[idx]]


def _load_cifar10_lt_manifest(path: str | Path) -> dict:
    manifest_path = Path(path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"CIFAR10_LT manifest not found: {manifest_path}")

    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    required_keys = {
        "version",
        "seed",
        "source_dataset",
        "class_order",
        "class_counts",
        "selected_indices",
    }
    missing = sorted(required_keys.difference(manifest))
    if missing:
        raise ValueError(f"CIFAR10_LT manifest missing required keys: {missing}")

    class_counts = [int(count) for count in manifest["class_counts"]]
    selected_indices = [int(index) for index in manifest["selected_indices"]]
    if len(set(selected_indices)) != len(selected_indices):
        raise ValueError("CIFAR10_LT manifest selected_indices must be unique.")
    selected_labels = manifest.get("selected_labels")
    if selected_labels is not None:
        selected_labels = [int(label) for label in selected_labels]
        if len(selected_labels) != len(selected_indices):
            raise ValueError("CIFAR10_LT manifest selected_labels length mismatch.")

    class_order = list(manifest["class_order"])
    if len(class_order) != len(class_counts):
        raise ValueError("CIFAR10_LT manifest class_order length mismatch.")
    if sum(class_counts) != len(selected_indices):
        raise ValueError("CIFAR10_LT manifest class_counts do not match selected_indices.")

    source_dataset = manifest.get("source_dataset", {})
    if not isinstance(source_dataset, dict):
        raise ValueError("CIFAR10_LT manifest source_dataset must be an object.")
    if source_dataset.get("name") != "cifar10":
        raise ValueError("CIFAR10_LT manifest source_dataset.name must be 'cifar10'.")
    if source_dataset.get("split") != "train":
        raise ValueError("CIFAR10_LT manifest source_dataset.split must be 'train'.")

    return {
        **manifest,
        "class_counts": class_counts,
        "class_order": class_order,
        "selected_indices": selected_indices,
        "selected_labels": selected_labels,
        "seed": int(manifest["seed"]),
        "source_dataset": source_dataset,
        "manifest_path": str(manifest_path),
    }


def dataset_meta(name: str) -> dict:
    """Return dataset metadata for supported vision datasets."""
    canonical = _canonical_name(name)
    if canonical == "mnist":
        return {"channels": 1, "resolution": 28, "num_classes": 10}
    if canonical == "cifar10":
        return {"channels": 3, "resolution": 32, "num_classes": 10}
    raise ValueError(f"Unsupported dataset: {name}")


def build_transforms(
    name: str,
    train: bool,
    augment: bool = True,
    output_range: str = "-1,1",
    image_size: int | None = None,
):
    """Build torchvision transforms for the requested dataset."""
    canonical = _canonical_name(name)
    meta = dataset_meta(canonical)
    target_size = int(image_size) if image_size is not None else int(meta["resolution"])

    transforms: list = []
    if target_size != meta["resolution"]:
        transforms.append(T.Resize((target_size, target_size)))
    if canonical == "cifar10" and train and augment:
        transforms.extend(
            [
                T.RandomCrop(target_size, padding=4),
                T.RandomHorizontalFlip(p=0.5),
            ]
        )

    transforms.append(T.ToTensor())
    transforms.append(T.ConvertImageDtype(torch.float32))

    if output_range == "-1,1":
        normalize = T.Normalize(
            mean=[0.5] * meta["channels"], std=[0.5] * meta["channels"]
        )
        transforms.append(normalize)
    elif output_range == "0,1":
        pass
    else:
        raise ValueError(f"Unsupported output_range: {output_range}")

    return T.Compose(transforms)


def build_dataset(
    name: str,
    root: str,
    train: bool,
    transform=None,
    download: bool = True,
    *,
    manifest_path: str | None = None,
    imbalance_factor: float | None = None,
    imbalance_type: str = "exp",
    seed: int = 0,
):
    """Build a torchvision dataset instance for supported vision datasets."""
    name = name.lower()
    canonical = _canonical_name(name)

    if canonical == "mnist":
        return tv_datasets.MNIST(
            root=root, train=train, transform=transform, download=download
        )
    if canonical == "cifar10":
        dataset = tv_datasets.CIFAR10(
            root=root, train=train, transform=transform, download=download
        )

        if name == "cifar10_lt" and train:
            use_manifest = manifest_path is not None or imbalance_factor is None
            if use_manifest:
                resolved_manifest_path = (
                    manifest_path if manifest_path is not None else DEFAULT_CIFAR10_LT_MANIFEST
                )
                manifest = _load_cifar10_lt_manifest(resolved_manifest_path)
                indices = manifest["selected_indices"]
                if any(index < 0 or index >= len(dataset) for index in indices):
                    raise ValueError("CIFAR10_LT manifest contains out-of-range indices.")

                selected_labels = manifest.get("selected_labels")
                if selected_labels is not None:
                    source_targets = list(dataset.targets)
                    actual_labels = [int(source_targets[index]) for index in indices]
                    if actual_labels != selected_labels:
                        raise ValueError(
                            "CIFAR10_LT manifest selected_labels do not match CIFAR-10 targets."
                        )

                dataset = SubsetWithTargets(dataset, indices)
                dataset.manifest = manifest
                dataset.manifest_path = manifest["manifest_path"]
                dataset.class_counts = list(manifest["class_counts"])
            else:
                factor = float(imbalance_factor)
                if not (0.0 < factor <= 1.0):
                    raise ValueError("imbalance_factor must satisfy 0 < imbalance_factor <= 1.")

                img_num_per_cls = _make_img_num_per_cls_cifar10(
                    num_classes=10,
                    img_max=5000,
                    imbalance_factor=factor,
                    imbalance_type=imbalance_type,
                )
                indices = _make_long_tailed_indices(
                    dataset.targets,
                    num_classes=10,
                    img_num_per_cls=img_num_per_cls,
                    seed=int(seed),
                )
                dataset = SubsetWithTargets(dataset, indices)

        return dataset

    raise ValueError(f"Unsupported dataset: {name}")
