"""Fixed-grid Yee derivative operators, assembled with Torch on the target device."""

import torch

from .constants import EPSILON_0, ETA_0


def forward_edge_mean(eps, axis):
    """Material halfway from node i to node i+1, including periodic seams."""
    return (eps + eps.roll(-1, axis)) / 2


def pml_depth(size, thickness, offset, *, device, dtype):
    """Fractional penetration from either inner face, in cell coordinates.

    Primary samples lie at i+1/2 in [0, size]. Edge offsets are relative
    to these samples. The periodic seam is the outermost edge.
    """
    if not thickness:
        return torch.zeros(size, device=device, dtype=dtype)
    x = torch.arange(size, device=device, dtype=dtype) + (0.5 + offset)
    return (thickness - torch.minimum(x, size - x)).clamp_min(0) / thickness


def stretch(omega, dl, size, thickness, forward, *, device, dtype, polarization="hz"):
    """Evaluate the stretch at the derivative's output location."""
    if polarization not in ("hz", "ez"):
        raise ValueError("Expected hz or ez polarization")
    if thickness == 0:
        return torch.ones(size, device=device, dtype=dtype)
    # Hz: D_b (node) D_f (right edge). Ez: D_f (node) D_b (left edge).
    offset = (0.5 if forward else 0) if polarization == "hz" else (0 if forward else -0.5)
    depth = pml_depth(size, thickness, offset, device=device, dtype=torch.float64)
    width = thickness * dl
    sigma = 60 / (ETA_0 * width) * depth**3
    return (1 - 1j * sigma / (omega * EPSILON_0)).to(dtype)


def derivative_entries(
    omega, shape, npml, dl, phases, *, device, dtype, polarization="hz"
) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    nx, ny = shape
    row = torch.arange(nx * ny, device=device)
    grid = row.reshape(shape)
    result = []
    for axis, size in [(0, nx), (1, ny)]:
        for forward in [True, False]:
            factor = stretch(
                omega,
                dl,
                size,
                npml[axis],
                forward,
                device=device,
                dtype=dtype,
                polarization=polarization,
            )
            scaling = (
                (1 / factor[:, None]).expand(shape)
                if axis == 0
                else (1 / factor[None, :]).expand(shape)
            )
            scaling = scaling.flatten()
            sign = 1 if forward else -1
            angle = torch.as_tensor(phases[axis], device=device, dtype=torch.float64)
            exponent = (sign * 1j) * angle
            if size == 1:
                # The Bloch neighbor is the cell itself. Combine both stencil
                # entries before scaling to preserve zero and small phases.
                difference = sign * torch.expm1(exponent).to(dtype)
                result.append((scaling * difference / dl, torch.stack((row, row))))
                continue
            col = torch.roll(grid, shifts=-sign, dims=axis).flatten()
            coord = row // ny if axis == 0 else row % ny
            edge = coord == (size - 1 if forward else 0)
            phase = torch.exp(exponent).to(dtype)
            neighbor = torch.where(edge, phase, 1.0) * sign
            diagonal = torch.full_like(neighbor, -sign)
            entries = torch.cat((diagonal * scaling, neighbor * scaling)) / dl
            result.append((entries, torch.stack((torch.cat((row, row)), torch.cat((row, col))))))
    return tuple(result)


def product_pattern(left, right, n):
    """Symbolic product for two fixed, at-most-two-entry-per-row stencils.

    The original entries are diagonal block then neighbor block. Keep every
    path (including zero and duplicate entries) to preserve material gradients.
    """
    lv, li = left
    rv, ri = right
    width = rv.numel() // n
    paths = li[1][:, None] + torch.arange(width, device=lv.device)[None, :] * n
    row = li[0][:, None].expand_as(paths).flatten()
    col = ri[1][paths].flatten()
    middle = li[1][:, None].expand_as(paths).flatten()
    values = (lv[:, None] * rv[paths]).flatten()
    return values, torch.stack((row, col)), middle


def compute_derivative_matrices(
    omega,
    shape,
    npml,
    dL,
    bloch_x=0.0,
    bloch_y=0.0,
    *,
    device=None,
    dtype=torch.complex128,
    polarization="hz",
):
    """Return four Torch sparse COO derivative matrices in Yee order."""
    n = shape[0] * shape[1]
    return tuple(
        torch.sparse_coo_tensor(i, v, (n, n)).coalesce()
        for v, i in derivative_entries(
            omega,
            shape,
            npml,
            dL,
            (bloch_x, bloch_y),
            device=device,
            dtype=dtype,
            polarization=polarization,
        )
    )


def curl_E(axis, Ex, Ey, Ez, dL):
    from .fdtd import curl
    from .tensor import as_tensor

    return curl(tuple(map(as_tensor, (Ex, Ey, Ez))), axis, dL, True)


def curl_H(axis, Hx, Hy, Hz, dL):
    from .fdtd import curl
    from .tensor import as_tensor

    return curl(tuple(map(as_tensor, (Hx, Hy, Hz))), axis, dL, False)
