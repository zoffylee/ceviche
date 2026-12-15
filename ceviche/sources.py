"""Differentiable plane-wave total-field/scattered-field sources."""

import math

import torch

from .constants import C_0, MU_0
from .solvers import matvec
from .tensor import as_tensor


def b_TFSF(fdfd, inside_mask, theta, *, background_index=1.0, discrete=True):
    """Return a source grid accepted by a single-frequency FDFD solve.

    The outside-field mask Q generates (Q A - A Q) f / (i omega).
    Place the injection contour in a homogeneous, lossless background.
    """
    if fdfd._polarization not in ("ez", "hz"):
        raise ValueError("TFSF requires a single-frequency Ez or Hz simulation")
    mask = as_tensor(inside_mask, device=fdfd.device, dtype=fdfd.dtype)
    if tuple(mask.shape) != fdfd.shape:
        raise ValueError("TFSF mask must match the simulation grid")
    field = compute_f(
        theta,
        2 * math.pi * C_0 / fdfd.omega,
        fdfd.dL,
        fdfd.shape,
        device=fdfd.device,
        dtype=fdfd.dtype,
        background_index=background_index,
        discrete=discrete,
    )
    q = 1 - mask.flatten()
    grid = fdfd._grid_operator
    if grid is None:
        values, indices = fdfd._make_A(fdfd.eps_r.flatten())
        rhs = q * matvec(values, indices, field) - matvec(values, indices, q * field)
    else:
        # Diagonal mass terms commute with the mask. Apply just the two
        # curl factors to avoid assembling a full sparse matrix on the GPU.
        def spatial(v):
            z = v.reshape(fdfd.shape)
            if fdfd._polarization == "hz":
                return grid.material_term(fdfd.eps_r, z).flatten()
            lap = grid.diff(0, grid.diff(1, z)) + grid.diff(2, grid.diff(3, z))
            return -lap.flatten() / MU_0

        rhs = q * spatial(field) - spatial(q * field)
    return (rhs / (1j * fdfd.omega)).reshape(fdfd.shape)


def compute_Q(inside_mask):
    mask = as_tensor(inside_mask).flatten()
    ids = torch.arange(mask.numel(), device=mask.device)
    return torch.sparse_coo_tensor(torch.stack((ids, ids)), 1 - mask, (mask.numel(), mask.numel()))


def compute_f(
    theta,
    lambda0,
    dL,
    shape,
    *,
    device=None,
    dtype=torch.float64,
    background_index=1.0,
    discrete=True,
):
    """Incident wave with phase normal (sin(theta), -cos(theta))."""
    if not math.isfinite(background_index) or background_index <= 0:
        raise ValueError("Use a positive real background index")
    theta = as_tensor(theta, device=device, dtype=dtype)
    sx, sy = theta.sin(), -theta.cos()
    target = 2 * math.pi * background_index * dL / lambda0
    phase = target
    if discrete:
        # Solve the five-point dispersion relation on the first branch.
        # Keep Newton iterations in Torch for angle derivatives.
        def symbol(k):
            return 4 * (torch.sin(0.5 * k * sx).square() + torch.sin(0.5 * k * sy).square())

        limit = math.pi / torch.maximum(sx.abs(), sy.abs())
        if (symbol(limit) <= target**2).any():
            raise ValueError("No resolved propagating plane wave at this angle and grid spacing")
        for _ in range(6 if target < 1.9 else 24):
            slope = 2 * (sx * torch.sin(phase * sx) + sy * torch.sin(phase * sy))
            phase = phase - (symbol(phase) - target**2) / slope
    x = torch.arange(shape[0], device=theta.device, dtype=dtype)[:, None]
    y = torch.arange(shape[1], device=theta.device, dtype=dtype)[None, :]
    return torch.exp(1j * phase * (x * sx + y * sy)).flatten()
