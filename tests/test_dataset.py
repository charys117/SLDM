import os
import pytest
import torch

from datasets.vision import build_dataset, build_transforms, dataset_meta


def _data_root():
    return os.environ.get("TORCHVISION_DATA_ROOT", "data/torchvision")


def _download_flag():
    return bool(int(os.environ.get("DOWNLOAD_DATA", "0")))


@pytest.mark.parametrize("name", ["mnist", "cifar10"])
@pytest.mark.parametrize("train", [True, False])
def test_build_dataset_smoke(name, train):
    root = _data_root()
    download = _download_flag()

    tfm = build_transforms(name=name, train=train, augment=False, output_range="-1,1")

    try:
        ds = build_dataset(
            name=name, root=root, train=train, transform=tfm, download=download
        )
    except RuntimeError as e:
        if not download:
            pytest.skip(
                f"{name} not found at {root} (set DOWNLOAD_DATA=1 to download). Error: {e}"
            )
        raise

    assert len(ds) > 0
    x, y = ds[0]

    meta = dataset_meta(name)
    C = meta["channels"]
    H = W = meta["resolution"]

    assert isinstance(x, torch.Tensor)
    assert x.shape == (C, H, W)
    assert x.dtype == torch.float32
    assert isinstance(y, int)
