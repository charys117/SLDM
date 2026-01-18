import pytest
import torch

from models.ddpm import Model


def _make_p(image_size: int, channels: int, model_channels: int, channel_mult, attn_resolutions):
    return {
        "data": {
            "image_size": image_size,
            "channels": channels,
        },
        "model": {
            "model_channels": model_channels,
            "channel_mult": list(channel_mult),
            "num_res_blocks": 1,            # keep unit test light
            "attn_resolutions": list(attn_resolutions),
            "dropout": 0.0,
            "resamp_with_conv": True,
            "use_scale_shift_norm": True,
        },
        "diffusion": {
            "diffusion_steps": 1000,
        }
    }


@pytest.mark.parametrize(
    "image_size,channels,channel_mult,attn_res",
    [
        # MNIST-like: ensure downsample count matches 28 -> 14 -> 7 and back
        (28, 1, (1, 2, 2), (14,)),
        # CIFAR10-like: 32 -> 16 -> 8 -> 4 and back
        (32, 3, (1, 2, 2, 2), (16,)),
    ],
)
def test_ddpm_forward_and_backward_unconditional(image_size, channels, channel_mult, attn_res):
    torch.manual_seed(0)

    p = _make_p(
        image_size=image_size,
        channels=channels,
        model_channels=32,
        channel_mult=channel_mult,
        attn_resolutions=attn_res,
    )

    model = Model(p)
    model.train()

    B = 4
    x = torch.randn(B, channels, image_size, image_size, dtype=torch.float32)
    t = torch.randint(low=0, high=1000, size=(B,), dtype=torch.int64)

    y = model(x, t)

    assert isinstance(y, torch.Tensor)
    assert y.shape == x.shape
    assert y.dtype == torch.float32

    # backward smoke test
    loss = (y ** 2).mean()
    loss.backward()

    # at least one parameter should have a finite gradient
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all().item() for g in grads)


@pytest.mark.parametrize(
    "image_size,channels,channel_mult,attn_res",
    [
        (28, 1, (1, 2, 2), (14,)),
        (32, 3, (1, 2, 2, 2), (16,)),
    ],
)
def test_ddpm_forward_conditional(image_size, channels, channel_mult, attn_res):
    torch.manual_seed(0)

    p = _make_p(
        image_size=image_size,
        channels=channels,
        model_channels=32,  # must be even for (ch//2, ch//2) embedding split
        channel_mult=channel_mult,
        attn_resolutions=attn_res,
    )
    p["model"]["class_cond"] = True
    p["model"]["num_classes"] = 10

    model = Model(p)
    model.eval()

    B = 4
    x = torch.randn(B, channels, image_size, image_size, dtype=torch.float32)
    t = torch.randint(low=0, high=1000, size=(B,), dtype=torch.int64)
    labels = torch.randint(low=0, high=10, size=(B,), dtype=torch.int64)

    with torch.no_grad():
        y = model(x, t, y=labels)

    assert y.shape == x.shape
    assert y.dtype == torch.float32


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_ddpm_cuda_smoke():
    torch.manual_seed(0)

    p = _make_p(
        image_size=32,
        channels=3,
        model_channels=32,
        channel_mult=(1, 2, 2, 2),
        attn_resolutions=(16,),
    )
    model = Model(p).cuda()

    B = 2
    x = torch.randn(B, 3, 32, 32, device="cuda")
    t = torch.randint(0, 1000, (B,), device="cuda")
    y = model(x, t)

    assert y.shape == x.shape
    assert y.is_cuda
