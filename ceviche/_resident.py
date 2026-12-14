"""Nested dissection with a reusable device-side scatter plan."""

import numpy as np
import torch

from ._tiles import axis_slots, border, layout


class Front:
    """One batch of equal-size fronts. Interior variables precede open edges."""

    def __init__(self, ids, k, neighbors, local, device):
        n = len(neighbors)
        self.k = k
        self.count, self.size = ids.shape

        def index(a):
            return torch.as_tensor(a, device=device, dtype=torch.long)

        self.inside = index(ids[:, :k])
        self.border = index(ids[:, k:])
        self.padding = tuple(index(t) for t in np.nonzero(ids[:, :k] == n))
        self.valid = tuple(index(t) for t in np.nonzero(ids[:, :k] < n))
        b, r, edge = np.nonzero(local >= 0)
        c = local[b, r, edge]
        src = ids[b, r]
        self.direct = tuple(index(t) for t in (b, r, c, 5 * src + edge))
        # Only boundary-to-interior entries need explicit reverse insertion.
        keep = c >= k
        opposite = np.array([0, 2, 1, 4, 3])
        back = 5 * neighbors[src[keep], edge[keep]] + opposite[edge[keep]]
        self.reverse = tuple(index(t) for t in (b[keep], c[keep], r[keep], back))
        self.links = []

    def matrix(self, values):
        block = values.new_zeros((self.count, self.size, self.size))
        for b, r, c, slot in (self.direct, self.reverse):
            block[b, r, c] = values[slot]
        b, r = self.padding
        block[b, r, r] = 1
        return block

    def rhs(self, sources):
        f = sources.new_zeros((self.count, self.size, sources.shape[-1]))
        f[:, : self.k] = sources[self.inside]
        return f

    def merge(self, a, f, child):
        if child is None:
            return
        ac, fc = child
        if self.k == self.size:
            # Identify both periodic copies of the last open edges.
            n = self.size - 1
            for i in (0, n):
                a[:, 1:, 1:] += ac[:, i : i + n, :n] + ac[:, i : i + n, n:]
                f[:, 1:] += fc[:, i : i + n]
        else:
            for take, dest in self.links:
                a[:, dest[:, None], dest] += ac[take]
                f[:, dest] += fc[take]


def _fronts(shape, device):
    """Build symbolic indices once, without inspecting material or source data."""
    w, nx, x = axis_slots(shape[0])
    h, ny, y = axis_slots(shape[1])
    cells = np.arange(np.prod(shape)).reshape(shape)
    n = cells.size
    neighbors = np.stack(
        [
            cells,
            np.roll(cells, -1, 0),
            np.roll(cells, 1, 0),
            np.roll(cells, -1, 1),
            np.roll(cells, 1, 1),
        ],
        axis=-1,
    ).reshape(n, 5)
    grid = np.full((nx * w, ny * h), n, dtype=np.int64)
    grid[np.ix_(x, y)] = cells
    gx, gy = np.repeat(x, shape[1]), np.tile(y, shape[0])
    split = None
    while True:
        k, points, lookup = layout(w, h, split)
        ox, oy = np.indices((nx, ny)).reshape(2, -1)
        ox, oy = ox * w, oy * h
        ids = grid[(ox[:, None] + points[0]) % len(grid), (oy[:, None] + points[1]) % grid.shape[1]]
        valid = ids[:, :k] < n
        near = neighbors[np.where(valid, ids[:, :k], 0)]
        dx = (gx[near] - ox[:, None, None]) % len(grid)
        dy = (gy[near] - oy[:, None, None]) % grid.shape[1]
        dx[~valid] = dy[~valid] = 0
        local = lookup[dx, dy]
        local[~valid] = -1
        front = Front(ids, k, neighbors, local, device)
        if split is not None:
            dw, dh = (w // 2, h) if split == 0 else (w, h // 2)
            children = np.arange(nx * ny * 2).reshape((nx, 2, ny) if split == 0 else (nx, ny, 2))
            for side in (0, 1):
                take = children[:, side, :] if split == 0 else children[:, :, side]
                dest = lookup[tuple(border(dw, dh) + side * np.array([[w - dw], [h - dh]]))]
                front.links.append(
                    (
                        torch.as_tensor(take.flatten(), device=device),
                        torch.as_tensor(dest, device=device, dtype=torch.long),
                    )
                )
        yield front
        if nx == ny == 1:
            break
        if ny == 1 or (nx > 1 and w <= h):
            w, nx, split = 2 * w, nx // 2, 0
        else:
            h, ny, split = 2 * h, ny // 2, 1
    root = np.r_[grid[0, :], grid[1:, 0]]
    positions = np.full(n + 1, -1)
    positions[root] = np.arange(len(root))
    positions[n] = -1
    local = positions[neighbors[np.where(root < n, root, 0)]]
    local[root == n] = -1
    yield Front(root[None], len(root), neighbors, local[None], device)


def _solve(a, b):
    result, info = torch.linalg.solve_ex(a, b)
    if info.any():
        raise ArithmeticError("Singular grid block")
    return result


class ResidentSystem:
    """All numerical data and reusable indices live on the selected Torch device."""

    def __init__(self, shape, columns):
        self.columns = columns
        self.fronts = list(_fronts(shape, columns.device))
        self.transpose = 5 * columns + columns.new_tensor([0, 2, 1, 4, 3])

    def solve(self, values, rhs, adjoint, options):
        if adjoint:
            values = values.flatten()[self.transpose].conj()
        flat = values.flatten()
        b = rhs.flatten(1).T
        sources = torch.cat((b, b.new_zeros((1, b.shape[1]))))
        child = None
        history = []
        for front in self.fronts:
            a, f = front.matrix(flat), front.rhs(sources)
            front.merge(a, f, child)
            k = front.k
            if k == front.size:
                solution = _solve(a, f)
            else:
                solved = _solve(a[:, :k, :k], torch.cat((a[:, :k, k:], f[:, :k]), dim=2))
                transfer, solution = solved.split([front.size - k, b.shape[1]], dim=2)
                child = (a[:, k:, k:] - a[:, k:, :k] @ transfer, f[:, k:] - a[:, k:, :k] @ solution)
                history.append((front, transfer, solution))
        field = torch.zeros_like(sources)
        for front, transfer, local in reversed(history + [(self.fronts[-1], None, solution)]):
            if transfer is not None:
                local = local - transfer @ field[front.border]
            valid = front.valid
            field[front.inside[valid]] = local[valid]
        x = field[:-1]
        residual = (values[:, :, None] * x[self.columns]).sum(1) - b
        error = torch.linalg.vector_norm(residual, dim=0)
        bound = options.atol + options.rtol * torch.linalg.vector_norm(b, dim=0)
        if not (torch.isfinite(error) & (error <= bound)).all():
            raise RuntimeError("Resident grid residual exceeds tolerance")
        return x.T.reshape(rhs.shape)
