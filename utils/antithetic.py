"""Antithetic utilities for neural BRDF reparameterization experiments.

The functions in this file intentionally operate in the *base domain* of the
sampler.  They do not create signed PDFs; they only change the coupling between
two samples while preserving each sample's marginal distribution.

For the reparam25 code base, the prior sample is a 2D standard normal obtained
from a 2D uniform sample by Box--Muller:

    z = sqrt(-2 log u0) * (cos(2 pi u1), sin(2 pi u1)).

The modes below are measure-preserving transformations of either the 2D normal
or its underlying 2D uniform sample.
"""

from __future__ import annotations

import math
from typing import Literal

import torch


AntitheticMode = Literal[
    "none",
    "identity",
    "negate",
    "gaussian_neg",
    "flip_x",
    "flip_y",
    "radial",
    "radial_neg",
]


def antithetic_gaussian(
    z: torch.Tensor,
    mode: str = "negate",
    eps: float = 1e-12,
) -> torch.Tensor:
    """Return an antithetic counterpart of a 2D standard normal sample.

    Args:
        z: Tensor with last dimension 2.  The samples are assumed to follow a
           standard 2D normal distribution.
        mode: Measure-preserving map to apply.
            - ``none`` / ``identity``: no-op, useful for ablations.
            - ``negate`` / ``gaussian_neg``: z -> -z.
            - ``flip_x``: (x, y) -> (-x, y).
            - ``flip_y``: (x, y) -> (x, -y).
            - ``radial``: reflect the Rayleigh CDF radius, F_R(r) -> 1-F_R(r).
            - ``radial_neg``: radial reflection followed by z -> -z.
        eps: Numerical clamp used near radius zero and in log operations.

    Returns:
        Tensor with the same shape as ``z`` and the same marginal distribution.
    """

    if mode in (None, "none", "identity"):
        return z
    if mode in ("negate", "gaussian_neg"):
        return -z
    if mode == "flip_x":
        out = z.clone()
        out[..., 0] = -out[..., 0]
        return out
    if mode == "flip_y":
        out = z.clone()
        out[..., 1] = -out[..., 1]
        return out
    if mode in ("radial", "radial_neg"):
        # For a 2D standard normal, R has CDF F_R(r)=1-exp(-r^2/2).
        # Reflecting F_R gives r' = F_R^{-1}(1-F_R(r)).  This couples center
        # and tail samples, which is useful for scale/roughness-like residuals.
        r = z.norm(dim=-1, keepdim=True)
        cdf = 1.0 - torch.exp(-0.5 * r.square())
        cdf = cdf.clamp(min=eps, max=1.0 - eps)
        r_reflect = torch.sqrt((-2.0 * torch.log(cdf)).clamp_min(0.0))
        out = z * (r_reflect / r.clamp_min(eps))
        if mode == "radial_neg":
            out = -out
        return out
    raise ValueError(f"Unknown antithetic Gaussian mode: {mode}")


def _clamp_unit_interval(x: torch.Tensor, eps: float) -> torch.Tensor:
    """Clamp to the open unit interval for Box--Muller stability."""

    return x.clamp(min=eps, max=1.0 - eps)


def antithetic_uniform(
    sample2: torch.Tensor,
    mode: str = "gaussian_neg",
    eps: float = 1e-12,
) -> torch.Tensor:
    """Return an antithetic counterpart of a 2D uniform sample.

    This is useful at rendering time because ``NeuReparam.sample_cond`` accepts a
    2D uniform sample and internally applies Box--Muller.

    Modes are chosen so that, after the repository's Box--Muller transform, they
    correspond to the Gaussian-space modes where possible.
    """

    if mode in (None, "none", "identity"):
        return sample2

    out = sample2.clone()

    if mode in ("negate", "gaussian_neg"):
        # Same radius, angle + pi, which is exactly z -> -z under Box--Muller.
        out[..., 1] = torch.remainder(out[..., 1] + 0.5, 1.0)
        return _clamp_unit_interval(out, eps)

    if mode == "flip_x":
        # theta -> pi - theta.
        out[..., 1] = torch.remainder(0.5 - out[..., 1], 1.0)
        return _clamp_unit_interval(out, eps)

    if mode == "flip_y":
        # theta -> -theta.
        out[..., 1] = torch.remainder(1.0 - out[..., 1], 1.0)
        return _clamp_unit_interval(out, eps)

    if mode == "radial":
        # The repo uses r=sqrt(-2 log u0).  Rayleigh CDF reflection maps
        # u0 -> 1-u0 while preserving the angular variable.
        out[..., 0] = 1.0 - out[..., 0]
        return _clamp_unit_interval(out, eps)

    if mode == "radial_neg":
        out[..., 0] = 1.0 - out[..., 0]
        out[..., 1] = torch.remainder(out[..., 1] + 0.5, 1.0)
        return _clamp_unit_interval(out, eps)

    if mode == "one_minus":
        return _clamp_unit_interval(1.0 - out, eps)

    raise ValueError(f"Unknown antithetic uniform mode: {mode}")


def pair_correlation(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Correlation coefficient between paired scalar estimators."""

    x = x.reshape(-1).float()
    y = y.reshape(-1).float()
    xm = x - x.mean()
    ym = y - y.mean()
    denom = xm.square().mean().sqrt() * ym.square().mean().sqrt()
    return (xm * ym).mean() / denom.clamp_min(eps)


def antithetic_variance_factor(corr: torch.Tensor) -> torch.Tensor:
    """Variance factor of the pair mean relative to one marginal sample.

    If the two samples have the same variance and correlation ``corr``, then
    Var((X+Y)/2) = Var(X) * (1+corr)/2.
    """

    return 0.5 * (1.0 + corr)


def equal_two_sample_factor(corr: torch.Tensor) -> torch.Tensor:
    """Variance factor relative to two independent samples.

    Two independent samples have factor 1/2 relative to one sample.  The
    antithetic pair has factor (1+corr)/2, so the ratio is 1+corr.
    """

    return 1.0 + corr
