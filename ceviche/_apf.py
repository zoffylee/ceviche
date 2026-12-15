"""First-order material pullbacks for projected Maxwell solves."""

from typing import NamedTuple

import torch

from .constants import EPSILON_0


class Terms(NamedTuple):
    """Sparse columns U, rows V and weights of -dA = U diag(w) V.

    Each term contributes to one (Ez) or two (Hz) material variables. The
    two stencils can have different weights at a Bloch seam or inside a PML.
    """

    nodes: torch.Tensor
    u: torch.Tensor
    v: torch.Tensor
    owners: torch.Tensor
    weights: torch.Tensor

    def scatter(self, eps, products):
        values = self.weights.conj() * products
        if not eps.is_complex():
            values = values.real
        grad = torch.zeros_like(eps.flatten())
        for ids in self.owners.T:
            grad.index_add_(0, ids, values)
        return grad.reshape_as(eps)


def terms(grid, eps, mask):
    cells = torch.arange(eps.numel(), device=eps.device).reshape_as(eps)
    if grid.polarization == "ez":
        nodes = cells[mask][:, None]
        ones = torch.ones_like(nodes, dtype=torch.complex128)
        return Terms(nodes, ones, ones, nodes, ones[:, 0] * (EPSILON_0 * grid.omega**2))

    axes = []
    for axis in (0, 1):
        # Edge i uses eps[i] and eps[i-1], but acts on fields i and i+1.
        active = mask | mask.roll(1, axis)
        i = cells[active]
        nxt = cells.roll(-1, axis)[active]
        prev = cells.roll(1, axis)[active]
        f, b = (d.reshape(2, -1) for d in grid.derivatives[2 * axis : 2 * axis + 2])
        ix = i // eps.shape[1] if axis == 0 else i % eps.shape[1]
        u = torch.stack((b[0, ix], b[1, (ix + 1) % b.shape[1]]), 1)
        v = f[:, ix].T
        edge = (eps.flatten()[i] + eps.flatten()[prev]) / 2
        axes.append(
            Terms(
                torch.stack((i, nxt), 1),
                u,
                v,
                torch.stack((i, prev), 1),
                0.5 / EPSILON_0 / edge.square(),
            )
        )
    return Terms(*(torch.cat(parts) for parts in zip(*axes, strict=True)))


def _selection(fronts, nodes, n):
    # Close the requested set under separator dependencies, from leaves to root.
    needed = nodes.new_zeros(n + 1, dtype=torch.bool)
    needed[nodes] = True
    levels = []
    for front in fronts:
        take = needed[front.inside].any(1).nonzero().flatten()
        if len(take) == front.count:
            take = slice(None)
        border = front.border[take]
        needed[border] = True
        needed[n] = False
        inside = front.inside[take]
        levels.append((take, inside, border))
        needed[inside] = True
        needed[n] = False
    slots = needed.cumsum(0)
    slots[n] = 0
    return levels, slots, int(needed.sum())


def _padded(data):
    return torch.cat((data, data.new_zeros((1, data.shape[1]))))


def local_gradient(grid, eps, mask, rhs, probes, grad_output, factors):
    """Condense all loads, then recover only selected subtrees in compact storage."""
    t = terms(grid, eps, mask)
    fronts = grid.resident.fronts
    levels, slots, count = _selection(fronts, t.nodes, eps.numel())
    grid.stats.update(recovered_cells=count, recovered_fields=0)
    sources = _padded(torch.cat((rhs.flatten(1).T, probes.mH @ grad_output), 1))
    child = None
    history = []
    for front, fac, (take, inside, border) in zip(fronts, factors, levels, strict=True):
        f = front.rhs(sources)
        front.merge(None, f, child)
        b, load = f[:, : front.k].chunk(2, dim=2)
        x = torch.linalg.lu_solve(fac.lu, fac.pivots, b)
        if front.size != front.k:
            reduction = torch.cat((fac.coupling @ x, fac.transfer.mH @ load), 2)
            child = (None, f[:, front.k :] - reduction)
        if len(inside):
            history.append((fac, take, inside, border, x[take], load[take].clone()))

    fields = sources.new_zeros((count + 1, sources.shape[1]))
    for fac, take, inside, border, x, load in reversed(history):
        if border.shape[1]:
            xb, yb = fields[slots[border]].chunk(2, dim=2)
            x = x - fac.transfer[take] @ xb
            load = load - fac.coupling[take].mH @ yb
        y = torch.linalg.lu_solve(fac.lu[take], fac.pivots[take], load, adjoint=True)
        valid = inside != eps.numel()
        fields[slots[inside[valid]]] = torch.cat((x, y), 2)[valid]

    x, y = fields[slots[t.nodes]].chunk(2, dim=2)
    vx = (t.v[..., None] * x).sum(1)
    uy = (t.u.conj()[..., None] * y).sum(1)
    return t.scatter(eps, (vx.conj() * uy).sum(1))


def _locations(fronts, cells):
    # Each physical node is eliminated exactly once. Inject the sparse U,V
    # entries only there, never allocating grid-by-total-rank arrays.
    where = cells.new_empty((cells.numel(), 3), dtype=torch.long)
    for level, front in enumerate(fronts):
        batch, row = front.valid
        ids = front.inside[batch, row]
        where[ids, 0] = level
        where[ids, 1] = batch
        where[ids, 2] = row
    return where


def _augmented_blocks(fronts, factors, sources, probes, locations, u, v, rectangular):
    """Project [C;V] A^-1 [B,U], optionally accumulating only the cross blocks."""
    m, n, r = len(probes), sources.shape[1], len(u)
    if rectangular:
        cu, vb = probes.new_zeros((m, r)), probes.new_zeros((r, n))
        block = None
    else:
        block = probes.new_zeros((m + r, n + r))
        cu, vb = block[:m, n:], block[m:, :n]
    child = observation = None
    for level, (front, fac) in enumerate(zip(fronts, factors, strict=True)):
        k = front.k
        f = front.rhs(sources, r)
        front.merge(None, f, child)
        c = front.observations(probes, observation, r)
        col, entry = (locations[..., 0] == level).nonzero(as_tuple=True)
        batch, row = locations[col, entry, 1:].unbind(1)
        f[batch, row, n + col] += u[col, entry]
        c[batch, m + col, row] += v[col, entry]
        solution = torch.linalg.lu_solve(fac.lu, fac.pivots, f[:, :k])
        if k != front.size:
            child = (None, f[:, k:] - fac.coupling @ solution)
            observation = c[:, :, k:] - c[:, :, :k] @ fac.transfer
        # Contract the front and node axes together, without a separate
        # output matrix for each tile.
        left = c[:, :, :k].mT.reshape(-1, m + r).T
        right = solution.reshape(-1, n + r)
        if block is None:
            cu.addmm_(left[:m], right[:, n:])
            vb.addmm_(left[m:], right[:, :n])
        else:
            block.addmm_(left, right)
    return cu, vb


def augmented_gradient(grid, eps, mask, rhs, probes, grad_output, factors, group_size, rectangular):
    """Accumulate the VJP from grouped rank-one material derivatives."""
    t = terms(grid, eps, mask)
    fronts = grid.resident.fronts
    locations = _locations(fronts, eps)[t.nodes]
    sources, rows = _padded(rhs.flatten(1).T), _padded(probes.T).T
    products = probes.new_empty(len(t.nodes))
    groups = self_entries = 0
    for start in range(0, len(t.nodes), group_size):
        part = slice(start, start + group_size)
        left, right = _augmented_blocks(
            fronts, factors, sources, rows, locations[part], t.u[part], t.v[part], rectangular
        )
        products[part] = ((left.mH @ grad_output) * right.conj()).sum(1)
        groups += 1
        if not rectangular:
            self_entries += len(right) ** 2
    grid.stats.update(
        augmentation_rank=len(t.nodes), groups=groups, self_entries=self_entries, recovered_fields=0
    )
    return t.scatter(eps, products)
