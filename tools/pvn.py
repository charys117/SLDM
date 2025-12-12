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
) -> torch.Tensor:
    """
    Sample from a skewed alpha-stable distribution using the PVN decomposition.

    Distribution:
        Y ~ S1(alpha, beta, 1, 0)

    Only the isotropic case is supported: for each batch element we draw
    scalar P and V and broadcast them across remaining dimensions, then mix
    with standard Gaussian noise.

    Parameters
    ----------
    alpha : float
        Stability parameter in (0, 2]. The case alpha == 1 is not supported.
    beta : float
        Skewness parameter in [-1, 1]. beta = 0 yields the symmetric case.
    size : sequence of int or torch.Size
        Shape of the output tensor. The first dimension is the batch size.
        The PVN decomposition is isotropic across the remaining dimensions.
    device : torch.device or str or None, optional
        Device on which to allocate the result. Defaults to CPU if None.
    dtype : torch.dtype or None, optional
        Floating dtype to use. Defaults to torch.float32 if None.
    clamp_p : float or None, optional
        If not None, clamp the positive-stable variable P to the interval
        [0, clamp_p] after enforcing non-negativity.
    clamp_v : float or None, optional
        If not None, clamp the skewed stable variable V to [-clamp_v, clamp_v].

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

    P_1d = levy_stable.rvs(
        alpha=alpha / 2.0,
        beta=1.0,
        size=(batch_size,),
        loc=0.0,
        scale=P_scale_t,
        generator=generator,
        device=device,
        dtype=dtype,
    )
    P_1d = torch.clamp(P_1d, min=0.0)
    if clamp_p is not None:
        P_1d = torch.clamp(P_1d, 0.0, float(clamp_p))
    if extra_dims:
        P = P_1d.view((batch_size,) + (1,) * len(extra_dims)).expand(size)
    else:
        P = P_1d

    V_1d = levy_stable.rvs(
        alpha=alpha,
        beta=1.0,
        size=(batch_size,),
        loc=0.0,
        scale=1.0,
        generator=generator,
        device=device,
        dtype=dtype,
    )
    if clamp_v is not None:
        V_1d = torch.clamp(V_1d, -float(clamp_v), float(clamp_v))
    if extra_dims:
        V = V_1d.view((batch_size,) + (1,) * len(extra_dims)).expand(size)
    else:
        V = V_1d

    N = torch.randn(size, device=device, dtype=dtype)
    Y = eta_t * torch.sqrt(P) * N + theta_t * V
    return Y
