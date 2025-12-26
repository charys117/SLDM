import torch
import torchvision.transforms as T
from torchvision import datasets as tv_datasets


def dataset_meta(name: str) -> dict:
    """Return dataset metadata for supported vision datasets."""
    name = name.lower()
    if name == "mnist":
        return {"channels": 1, "resolution": 28, "num_classes": 10}
    if name == "cifar10":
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
    meta = dataset_meta(name)
    name = name.lower()
    target_size = int(image_size) if image_size is not None else int(meta["resolution"])

    transforms: list = []
    if target_size != meta["resolution"]:
        transforms.append(T.Resize((target_size, target_size)))
    if name == "cifar10" and train and augment:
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
):
    """Build a torchvision dataset instance for supported vision datasets."""
    name = name.lower()
    if name == "mnist":
        return tv_datasets.MNIST(
            root=root, train=train, transform=transform, download=download
        )
    if name == "cifar10":
        return tv_datasets.CIFAR10(
            root=root, train=train, transform=transform, download=download
        )
    raise ValueError(f"Unsupported dataset: {name}")
