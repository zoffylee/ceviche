"""Batched nested dissection for periodic five-point Ceviche operators.

Each tile eliminates its interior and passes a Schur complement on its four
open edges to its parent. Merging two neighboring tiles eliminates their shared
edge. The last two periodic lines close the grid, then back substitution
reconstructs all fields. Only the small dense systems run through torch.linalg.
"""

import numpy as np
import torch


def axis_slots(n):
    """Reserve equally sized tiles. Any unused slots are isolated, never physical cells."""
    if n < 5:
        raise ValueError("Expected at least five nodes in each direction")
    count = 1 << (int(n // 5).bit_length() - 1)
    width = (n + count - 1) // count
    starts = np.arange(count + 1) * n // count
    block = np.repeat(np.arange(count), np.diff(starts))
    return width, count, block * width + np.arange(n) - starts[block]


def border(w, h):
    """Open edges. Opposite edges coincide pairwise at the torus root."""
    x, y = np.arange(1, w), np.arange(1, h)
    left = np.stack([0 * y, y])
    bottom = np.stack([x, 0 * x])
    return np.hstack((left, bottom, left + [[w], [0]], bottom + [[0], [h]]))


def layout(w, h, split):
    if split is None:
        inside = np.indices((w - 1, h - 1)).reshape(2, -1) + 1
    elif split == 0:
        inside = np.stack([np.full(h - 1, w // 2), np.arange(1, h)])
    else:
        inside = np.stack([np.arange(1, w), np.full(w - 1, h // 2)])
    nodes = np.hstack([inside, border(w, h)])
    lookup = np.full((w + 1, h + 1), -1, dtype=np.int32)
    lookup[tuple(nodes)] = np.arange(nodes.shape[1])
    return inside.shape[1], nodes, lookup


class TiledSystem:
    def __init__(self, matrix, rhs, shape, device):
        if len(shape) != 2 or min(shape) < 5:
            raise ValueError("Expected a two-dimensional grid with at least five cells per axis")
        n = int(np.prod(shape))
        if matrix.shape != (n, n) or rhs.ndim != 2 or rhs.shape[0] != n or not rhs.shape[1]:
            raise ValueError("Inconsistent grid, matrix or right hand side")
        if (
            matrix.format != "csr"
            or not matrix.has_canonical_format
            or not np.all(np.diff(matrix.indptr) == 5)
        ):
            raise ValueError("Expected a canonical five-point CSR matrix")
        if matrix.dtype != np.complex128 or rhs.dtype != np.complex128:
            raise ValueError("Expected complex128 coefficients and right hand sides")
        self.device = device
        self.n = n
        self.rhs = rhs
        self.nr = rhs.shape[1]
        self.matrix = matrix
        self.columns = matrix.indices.reshape(n, 5)
        self.forward = matrix.data.reshape(n, 5)
        # Degree and symmetry alone do not guarantee locality. A nonlocal edge
        # could otherwise be dropped as if its endpoint had been eliminated.
        stride = shape[1]
        for start in range(0, n, 200_000):
            stop = min(start + 200_000, n)
            i = np.arange(start, stop, dtype=np.int64)
            j = i % stride
            expected = np.stack(
                [
                    i,
                    (i - stride) % n,
                    (i + stride) % n,
                    i - j + (j - 1) % stride,
                    i - j + (j + 1) % stride,
                ],
                axis=1,
            )
            expected.sort(axis=1)
            if not np.array_equal(self.columns[start:stop], expected):
                raise ValueError("Expected the periodic five-point stencil in x-major order")
        transpose = matrix.T.tocsr()
        self.reverse = transpose.data.reshape(n, 5)
        w, nx, x = axis_slots(shape[0])
        h, ny, y = axis_slots(shape[1])
        self.leaf = (w, h)
        # n denotes a dummy slot. It has a unit diagonal, zero RHS and no connections.
        self.grid = np.full((nx * w, ny * h), n, dtype=np.int32)
        self.grid[np.ix_(x, y)] = np.arange(n).reshape(shape)
        self.x = np.repeat(x, shape[1]).astype(np.int32)
        self.y = np.tile(y, shape[0]).astype(np.int32)

    def tensor(self, a):
        return torch.as_tensor(a, device=self.device)

    def insert(self, block, ids, origin, lookup):
        # Add original entries incident on the nodes eliminated at this level.
        # Connections to previously eliminated interiors are in the child updates.
        k = ids.shape[1]
        size = block.shape[1]
        valid = ids < self.n
        active = np.where(valid, ids, 0)
        neighbors = self.columns[active]
        dx = (self.x[neighbors] - origin[0, :, None, None]) % len(self.grid)
        dy = (self.y[neighbors] - origin[1, :, None, None]) % self.grid.shape[1]
        dx[~valid] = dy[~valid] = 0
        local = lookup[dx, dy]
        batch, row, edge = np.nonzero((local >= 0) & valid[:, :, None])
        col = local[batch, row, edge]
        source = active[batch, row]
        block[self.tensor(batch), self.tensor(row), self.tensor(col)] = self.tensor(
            self.forward[source, edge]
        )
        keep = col >= k
        block[self.tensor(batch[keep]), self.tensor(col[keep]), self.tensor(row[keep])] = (
            self.tensor(self.reverse[source[keep], edge[keep]])
        )
        block[:, :k, size:] = self.tensor(self.rhs[active] * valid[:, :, None])
        batch, row = np.nonzero(~valid)
        block[self.tensor(batch), self.tensor(row), self.tensor(row)] = 1

    def condense(self, w, h, split, child, region=None):
        k, points, lookup = layout(w, h, split)
        size = points.shape[1]
        x, y, width, height = region or (0, 0, *self.grid.shape)
        nx, ny = width // w, height // h
        origins = (np.indices((nx, ny)).reshape(2, -1).T * (w, h)).T.astype(np.int32)
        origins[0] += x
        origins[1] += y
        ix = (origins[0, :, None] + points[0]) % len(self.grid)
        iy = (origins[1, :, None] + points[1]) % self.grid.shape[1]
        ids = self.grid[ix, iy]
        links = []
        if child is not None:
            dims = np.array([w, h])
            dims[split] //= 2
            shift = np.zeros((2, 1), dtype=int)
            shift[split] = dims[split]
            for offset in (0, 1):
                dest = lookup[tuple(border(*dims) + offset * shift)]
                cols = np.r_[dest, size : size + self.nr]
                links.append((self.tensor(dest), self.tensor(cols)))
            if split == 0:
                child = child.reshape(nx, 2, ny, *child.shape[-2:]).transpose(1, 2)
            else:
                child = child.reshape(nx, ny, 2, *child.shape[-2:])
        # Bound transient storage independently of the number of tiles.
        count = max(1, 8_000_000 // (size * (size + self.nr)))
        update = torch.empty(
            (nx * ny, size - k, size - k + self.nr), dtype=torch.complex128, device=self.device
        )
        coeff = update.new_empty((nx * ny, k, size - k + self.nr))
        for start in range(0, nx * ny, count):
            sl = slice(start, min(start + count, nx * ny))
            batch = sl.stop - start
            block = update.new_zeros((batch, size, size + self.nr))
            self.insert(block, ids[sl, :k], origins[:, sl], lookup)
            if child is not None:
                inds = torch.arange(start, sl.stop, device=self.device)
                for j, (rows, cols) in enumerate(links):
                    block[:, rows[:, None], cols] += child[inds // ny, inds % ny, j]
            # [Aii Aib fi; Abi Abb fb] -> [Abb fb] - Abi Aii^-1 [Aib fi].
            solved, info = torch.linalg.solve_ex(block[:, :k, :k], block[:, :k, k:])
            if info.any():
                raise ArithmeticError("Singular interior block")
            coeff[sl] = solved
            torch.baddbmm(block[:, k:, k:], block[:, k:, :k], solved, alpha=-1, out=update[sl])
            del block, solved
        return update, (ids, coeff)

    def finish(self, update, history):
        # Identify the two pairs of periodic edges. The corner is a single unknown.
        edges = np.r_[self.grid[0, 0], self.grid[0, 1:], self.grid[1:, 0]]
        active = edges < self.n
        good = edges[active]
        root = np.eye(len(edges), dtype=complex)
        root[np.ix_(active, active)] = self.matrix[good][:, good].toarray()
        rhs = np.zeros((len(edges), self.nr), dtype=complex)
        rhs[active] = self.rhs[good]
        a, f = self.tensor(root), self.tensor(rhs)
        n = len(edges) - 1
        for i in (0, n):
            part = update[0, i : i + n]
            a[1:, 1:] += part[:, :n] + part[:, n : 2 * n]
            f[1:] += part[:, 2 * n :]
        field = f.new_zeros((self.n + 1, self.nr))
        field[self.tensor(good)] = torch.linalg.solve(a, f)[self.tensor(active)]
        self.recover(field, history)
        return field[:-1].cpu().numpy()

    def recover(self, field, history):
        for ids, coeff in reversed(history):
            k = coeff.shape[1]
            inside = ids[:, :k]
            mask = inside < self.n
            border_values = field[self.tensor(ids[:, k:])]
            values = coeff[:, :, -self.nr :] - coeff[:, :, : -self.nr] @ border_values
            field[self.tensor(inside[mask])] = values[self.tensor(mask)]


@torch.no_grad()
def tiled_solve(matrix, rhs, shape, device="cuda"):
    """Factor once for all incident waves. No dense full-grid matrix is constructed."""
    system = TiledSystem(matrix, rhs, shape, device)
    w, h = system.leaf
    width, height = system.grid.shape
    history = []
    update = split = None
    while True:
        update, record = system.condense(w, h, split, update)
        history.append(record)
        if w == width and h == height:
            return system.finish(update, history)
        if h == height or (w < width and w <= h):
            w *= 2
            split = 0
        else:
            h *= 2
            split = 1
