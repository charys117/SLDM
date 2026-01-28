from typing import Sequence

import torch

from . import levy_stable


def rvs(
    alpha: float,
    beta: float,
    size: Sequence[int] | torch.Size,
    generator: torch.Generator | None = None,
    device: str | torch.device | None = None,
    dtype: torch.dtype | None = None,
    clamp_p: float | None = None,
    clamp_v: float | None = None,
    mode: str = "isotropic",
) -> torch.Tensor:
    """
    Sample from a skewed alpha-stable distribution using the PVN decomposition.

    Distribution:
        Y ~ S1(alpha, beta, 1, 0)

    Supported modes:
        - "isotropic": scalar P and V per batch element, broadcast across remaining
          dimensions (current behavior).
        - "elementwise_v": scalar P per batch element, V sampled elementwise.
        - "elementwise_pv": both P and V sampled elementwise.

    Parameters
    ----------
    alpha : float
        Stability parameter in (0, 2]. The case alpha == 1 is not supported.
    beta : float
        Skewness parameter in [-1, 1]. beta = 0 yields the symmetric case.
    size : sequence of int or torch.Size
        Shape of the output tensor. The first dimension is the batch size.
        In isotropic mode the PVN decomposition is broadcast across remaining
        dimensions; elementwise modes sample per element.
    device : torch.device or str or None, optional
        Device on which to allocate the result. Defaults to CPU if None.
    dtype : torch.dtype or None, optional
        Floating dtype to use. Defaults to torch.float32 if None.
    clamp_p : float or None, optional
        If not None, clamp the positive-stable variable P to the interval
        [0, clamp_p] after enforcing non-negativity.
    clamp_v : float or None, optional
        If not None, clamp the skewed stable variable V to [-clamp_v, clamp_v].
    mode : str, optional
        Controls how P and V are sampled and broadcast. Supported values are
        "isotropic", "elementwise_v", and "elementwise_pv".

    Returns
    -------
    Y : torch.Tensor
        Samples of shape `size` from S1(alpha, beta, 1, 0).

    Notes
    -----
    Parameterization is Nolan's S1. For abs(beta) > 0 and alpha != 1, we use
    the Positive Variable Normalization (PVN) representation (Teimouri, 2018):

        P ~ S1(alpha/2, 1, c_P, 0),    positive alpha/2-stable
        V ~ S1(alpha,   1, 1,   0),    maximally right-skewed alpha-stable
        N ~ N(0, 1) i.i.d.

        with
            c_P = 2 * cos(pi * alpha / 4) ** (2 / alpha)

        and mixing coefficients
            eta   = (1 - |beta|) ** (1 / alpha)
            theta = sign(beta) * |beta| ** (1 / alpha)

        Then
            Y = eta * sqrt(P) * N + theta * V

    When beta is numerically zero, the PVN path is skipped and we call the
    base stable sampler directly:
        Y ~ S1(alpha, 0, 1, 0).
    """
    size = tuple(size)
    if len(size) == 0:
        raise ValueError("size must be non-empty.")
    batch_size = size[0]

    if device is None:
        device = torch.device("cpu")
    elif isinstance(device, str):
        device = torch.device(device)

    dtype = dtype or torch.float32

    supported_modes = ("isotropic", "elementwise_v", "elementwise_pv")
    if mode not in supported_modes:
        raise ValueError(
            f"Unsupported mode '{mode}'. Supported modes: {', '.join(supported_modes)}."
        )

    # Isotropic V broadcasts a per-image skew term for beta != 0; elementwise modes avoid DC shifts.
    if mode in ("isotropic", "elementwise_v"):
        P_size = (batch_size,)
    else:
        P_size = size

    if mode == "isotropic":
        V_size = (batch_size,)
    else:
        V_size = size

    alpha_t = torch.as_tensor(alpha, dtype=dtype, device=device)
    beta_t = torch.as_tensor(beta, dtype=dtype, device=device)

    if torch.any((alpha_t <= 0) | (alpha_t > 2)):
        raise ValueError("alpha must be in (0, 2].")
    if torch.any((beta_t < -1) | (beta_t > 1)):
        raise ValueError("beta must be in [-1, 1].")

    abs_beta_t = beta_t.abs()
    eta_t = (1.0 - abs_beta_t) ** (1.0 / alpha_t)
    theta_t = torch.sign(beta_t) * abs_beta_t ** (1.0 / alpha_t)
    P_scale_t = 2.0 * torch.cos(torch.pi * alpha_t / 4.0) ** (2.0 / alpha_t)

    extra_dims = size[1:]

    P = levy_stable.rvs(
        alpha=alpha / 2.0,
        beta=1.0,
        size=P_size,
        loc=0.0,
        scale=P_scale_t,
        generator=generator,
        device=device,
        dtype=dtype,
    )
    P = torch.clamp(P, min=0.0)
    if clamp_p is not None:
        P = torch.clamp(P, 0.0, float(clamp_p))
    if P_size == (batch_size,) and extra_dims:
        P = P.view((batch_size,) + (1,) * len(extra_dims)).expand(size)

    V = levy_stable.rvs(
        alpha=alpha,
        beta=1.0,
        size=V_size,
        loc=0.0,
        scale=1.0,
        generator=generator,
        device=device,
        dtype=dtype,
    )
    if clamp_v is not None:
        V = torch.clamp(V, -float(clamp_v), float(clamp_v))
    if V_size == (batch_size,) and extra_dims:
        V = V.view((batch_size,) + (1,) * len(extra_dims)).expand(size)

    N = torch.randn(size, device=device, dtype=dtype)
    Y = eta_t * torch.sqrt(P) * N + theta_t * V
    return Y
