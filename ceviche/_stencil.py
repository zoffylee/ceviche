"""Incremental five-point assembly for a fixed single-frequency grid."""

import numpy as np
import torch
from scipy.sparse import csr_matrix

from .constants import EPSILON_0, MU_0


class StencilCache:
    """Keep coefficients in self, +x, -x, +y, -y order or in sorted host CSR."""

    def __init__(self, grid, shape, device, *, csr):
        self.shape = shape
        self.hz = grid.polarization == "hz"
        self.mass = (MU_0 if self.hz else -EPSILON_0) * grid.omega**2
        self.last = None
        self.rows_updated = 0
        n = int(np.prod(shape))
        cells = torch.arange(n, device=device).reshape(shape)
        neighbors = [cells]
        self.paths = []
        for axis in (0, 1):
            neighbors.extend([cells.roll(-1, axis), cells.roll(1, axis)])
            f, b = (v.to(device).reshape(2, -1) for v in grid.derivatives[2 * axis : 2 * axis + 2])
            left, right = (b, f) if self.hz else (f, b)
            # Two paths via the row itself and two via the neighboring edge.
            other = right.roll(1 if self.hz else -1, 1)
            self.paths.append(
                (left[0] * right[0], left[0] * right[1], left[1] * other[1], left[1] * other[0])
            )
        self.columns = torch.stack(neighbors, dim=-1).reshape(n, 5)
        self.values = torch.empty((n, 5), dtype=torch.complex128, device=device)
        if not self.hz:
            self.static_diagonal = self.values.new_empty(n)
        self.matrix = None
        if csr:
            if n > np.iinfo(np.int32).max // 5:
                raise ValueError("Grid exceeds 32-bit CSR indexing")
            columns, self.order = self.columns.sort(dim=1)
            self.matrix = csr_matrix(
                (
                    self.values.numpy().ravel(),
                    columns.numpy().ravel().astype(np.int32),
                    np.arange(0, 5 * n + 1, 5, dtype=np.int32),
                ),
                shape=(n, n),
                copy=False,
            )

    def _rows(self, flat, ids):
        cols = self.columns[ids]
        diag = torch.full_like(ids, self.mass if self.hz else 0, dtype=torch.complex128)
        edges = []
        for axis, path in enumerate(self.paths):
            i = ids // self.shape[1] if axis == 0 else ids % self.shape[1]
            d0, near, d1, far = (term[i] for term in path)
            if self.hz:
                prev = cols[:, 2 + 2 * axis]
                prev2 = self.columns[prev, 2 + 2 * axis]
                e0 = (flat[ids] + flat[prev]) / 2
                e1 = (flat[prev] + flat[prev2]) / 2
                if ((e0 == 0) | (e1 == 0) | ~torch.isfinite(e0) | ~torch.isfinite(e1)).any():
                    raise ValueError(
                        "Hz requires finite, nonzero edge-averaged relative permittivity"
                    )
                diag += d0 / e0 / EPSILON_0 + d1 / e1 / EPSILON_0
                edges.extend([near / e0 / EPSILON_0, far / e1 / EPSILON_0])
            else:
                diag -= (d0 + d1) / MU_0
                edges.extend([-far / MU_0, -near / MU_0])
        if not self.hz:
            self.static_diagonal[ids] = diag
            diag += self.mass * flat[ids]
        return torch.stack([diag, *edges], dim=1)

    def update(self, eps):
        flat = eps.detach().to(self.values.device).reshape(-1)
        if not torch.isfinite(flat).all():
            raise ValueError("Nonfinite permittivity")
        if self.last is None:
            ids = self.columns[:, 0]
        else:
            changed = (self.last != flat).reshape(self.shape)
            if self.hz:
                # D_b diag(2 / (eps[i] + eps[i-1])) D_f touches two preceding cells.
                affected = changed.clone()
                for axis in (0, 1):
                    affected |= changed.roll(1, axis) | changed.roll(2, axis)
                changed = affected
            ids = changed.flatten().nonzero().flatten()
        self.rows_updated = ids.numel()
        if self.rows_updated:
            # Bound temporary storage. An interrupted update invalidates the snapshot.
            diagonal_only = not self.hz and self.last is not None
            self.last = None
            for chunk in ids.split(200_000):
                if diagonal_only:
                    pos = 0 if self.matrix is None else self.order[chunk].argmin(dim=1)
                    self.values[chunk, pos] = self.static_diagonal[chunk] + self.mass * flat[chunk]
                    continue
                rows = self._rows(flat, chunk)
                if self.matrix is not None:
                    rows = rows.gather(1, self.order[chunk])
                self.values[chunk] = rows
            self.last = flat.clone()
        return self.values
