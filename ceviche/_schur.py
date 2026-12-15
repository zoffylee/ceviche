"""Low-rank reverse sweep through the augmented nested-dissection tree."""

import torch

from ._apf import _padded
from .constants import EPSILON_0
from .derivatives import forward_edge_mean


def _replay(fronts, factors, rhs, probes, g):
    """Recompute condensed loads with observation rows compressed by the seed."""
    sources = _padded(torch.cat((rhs.flatten(1).T, probes.mH @ g), 1))
    child = None
    tape = []
    for front, fac in zip(fronts, factors, strict=True):
        k = front.k
        f = front.rhs(sources)
        front.merge(None, f, child)
        b, load = f[:, :k].chunk(2, dim=2)
        x = torch.linalg.lu_solve(fac.lu, fac.pivots, b)
        tape.append((x, load.clone()))
        if k < front.size:
            reduction = torch.cat((fac.coupling @ x, fac.transfer.mH @ load), 2)
            child = (None, f[:, k:] - reduction)
    return tape


def _split(front, child, pairs):
    """Pull back a merge, including both identified copies at the periodic root."""
    if front.k == front.size:
        return pairs[:, 1:].repeat(1, 2, 1)
    result = pairs.new_empty((child.count, child.size - child.k, pairs.shape[2]))
    for take, dest in front.links:
        result[take] = pairs[:, dest]
    return result


def _material_vjp(grid, eps, negative_grad):
    """Contract the five owned stencil entries per row with -dA/deps."""
    if grid.polarization == "ez":
        result = negative_grad[:, 0].reshape_as(eps) * (EPSILON_0 * grid.omega**2)
    else:
        result = torch.zeros_like(eps, dtype=negative_grad.dtype)
        diagonal = negative_grad[:, 0].reshape_as(eps)
        for axis, path in enumerate(grid.cache.paths):
            shape = (-1, 1) if axis == 0 else (1, -1)
            d0, near, d1, far = (p.conj().reshape(shape) for p in path)
            plus = negative_grad[:, 1 + 2 * axis].reshape_as(eps)
            minus = negative_grad[:, 2 + 2 * axis].reshape_as(eps)
            # Group by edge before distributing the derivative of the mean.
            dot = d0 * diagonal + near * plus + (d1 * diagonal + far * minus).roll(-1, axis)
            mean = forward_edge_mean(eps, axis)
            edge = (0.5 / EPSILON_0) * dot / mean.conj().square()
            result += edge + edge.roll(1, axis)
    return result if eps.is_complex() else result.real


def schur_gradient(grid, eps, rhs, probes, g, factors, saved):
    """Apply dS = [-L,I] dF [-T;I] at each front, starting from -g.

    L = [Abi;Ci] Aii^-1, T = Aii^-1 [Aib,Bi]. Factor the cotangent
    as -Y X^H, initially Y=g and X=I. Only separator factors propagate
    to children. Sample the product at original stencil slots before
    discarding the current level. No dense Schur cotangent is formed.
    """
    fronts = grid.resident.fronts
    if saved:
        tape = list(zip(saved[::2], saved[1::2], strict=True))
    else:
        tape = _replay(fronts, factors, rhs, probes, g)
    negative_grad = rhs.new_empty(eps.numel() * 5)
    boundary = None
    for level in reversed(range(len(fronts))):
        front, fac = fronts[level], factors[level]
        x, load = tape.pop()
        if saved:
            load = load.mH @ g
        if boundary is not None:
            xb, yb = boundary.chunk(2, dim=2)
            x = x - fac.transfer @ xb
            load = load - fac.coupling.mH @ yb
        y = torch.linalg.lu_solve(fac.lu, fac.pivots, load, adjoint=True)
        # Both factors carry the same minus sign, which cancels in Y X^H.
        pairs = torch.cat((x, y), 2)
        if boundary is not None:
            pairs = torch.cat((pairs, boundary), 1)
        x, y = pairs.chunk(2, dim=2)
        # Bound temporary gathers for wide batches of incident channels.
        width = max(1, 4_000_000 // len(rhs))
        for batch, row, col, slot in (front.direct, front.reverse):
            for start in range(0, len(slot), width):
                s = slice(start, start + width)
                b = batch[s]
                negative_grad[slot[s]] = (y[b, row[s]] * x[b, col[s]].conj()).sum(1)
        if level:
            boundary = _split(front, fronts[level - 1], pairs)
    grid.stats.update(
        recovered_fields=0, schur_levels=len(fronts), replayed_levels=0 if saved else len(fronts)
    )
    return _material_vjp(grid, eps, negative_grad.reshape(-1, 5))
