import torch
import torchvision.transforms as T
from torchvision import datasets as tv_datasets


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
            factor = 0.01 if imbalance_factor is None else float(imbalance_factor)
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
