import numpy as np
import pytest
import torch
from PIL import Image

from datasets.vision import build_transforms, dataset_meta


@pytest.mark.parametrize(
    "name,hw,channels",
    [
        ("mnist", (28, 28), 1),
        ("cifar10", (32, 32), 3),
    ],
)
def test_dataset_meta(name, hw, channels):
    meta = dataset_meta(name)
    assert meta["channels"] == channels
    assert meta["resolution"] == hw[0]
    assert meta["num_classes"] == 10


@pytest.mark.parametrize(
    "name,output_range",
    [
        ("mnist", "-1,1"),
        ("mnist", "0,1"),
        ("cifar10", "-1,1"),
        ("cifar10", "0,1"),
    ],
)
def test_build_transforms_pil_output_shape_dtype_and_range(name, output_range):
    meta = dataset_meta(name)
    C = meta["channels"]
    H = W = meta["resolution"]

    if C == 1:
        arr = np.random.randint(0, 256, size=(H, W), dtype=np.uint8)
        img = Image.fromarray(arr, mode="L")
    else:
        arr = np.random.randint(0, 256, size=(H, W, C), dtype=np.uint8)
        img = Image.fromarray(arr, mode="RGB")

    tfm = build_transforms(name=name, train=False, augment=False, output_range=output_range)
    x = tfm(img)

    assert isinstance(x, torch.Tensor)
    assert x.dtype == torch.float32
    assert x.shape == (C, H, W)

    xmin = float(x.min().item())
    xmax = float(x.max().item())

    if output_range == "0,1":
        assert xmin >= -1e-6
        assert xmax <= 1.0 + 1e-6
    elif output_range == "-1,1":
        assert xmin >= -1.0 - 1e-6
        assert xmax <= 1.0 + 1e-6
    else:
        raise AssertionError("unexpected output_range in test")
