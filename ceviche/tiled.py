"""Hybrid direct solvers for Ceviche's two-dimensional five-point stencils.

CSR assembly and graph indices reside on the host. Dense fronts are solved on
the selected Torch device. The low-level NumPy routines are forward only.
"""

from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from scipy.sparse import coo_matrix, csr_matrix

from ._tiles import TiledSystem, border, layout, tiled_solve
from .constants import EPSILON_0, MU_0
from .derivatives import derivative_entries, product_pattern

__all__ = ["assemble_strips", "streamed_solve", "tiled_solve"]


def assemble_strips(epsilon, omega, dl, pml, *, polarization="hz", phases=(0.0, 0.0)):
    """Expand Ceviche's 1D derivative products in strips, retaining its edge averages."""
    epsilon = np.asarray(epsilon)
    nx, ny = epsilon.shape
    widths = (pml, pml) if np.isscalar(pml) else tuple(pml)
    if polarization not in ("hz", "ez") or min(nx, ny) < 5:
        raise ValueError("Expected an Hz or Ez grid with at least five cells per axis")
    if not np.isfinite(epsilon).all():
        raise ValueError("Nonfinite permittivity")
    n = nx * ny
    if n > np.iinfo(np.int32).max // 5:
        raise ValueError("Grid exceeds 32-bit CSR indexing")
    flat = epsilon.ravel()
    paths = []
    for size, width, phase in zip((nx, ny), widths, phases, strict=True):
        if width < 0 or 2 * width > size:
            raise ValueError("Invalid PML width")
        forward, backward, *_ = derivative_entries(
            omega,
            (size, 1),
            (width, 0),
            dl,
            (phase, 0.0),
            device="cpu",
            dtype=torch.complex128,
            polarization=polarization,
        )
        if polarization == "ez":
            forward, backward = backward, forward
        values, indices, middle = product_pattern(backward, forward, size)
        paths.append([v.numpy().reshape(2, size, 2) for v in (values, indices[1], middle)])
    data = np.empty(5 * n, dtype=np.complex128)
    columns = np.empty(5 * n, dtype=np.int32)
    # Preserve the diagonal and all eight paths until the same COO -> CSR reduction.
    for start in range(0, n, 200_000):
        stop = min(start + 200_000, n)
        ids = np.arange(start, stop, dtype=np.int32)
        diagonal = (
            np.full(len(ids), MU_0 * omega**2, dtype=complex)
            if polarization == "hz"
            else -EPSILON_0 * omega**2 * flat[start:stop]
        )
        values = [diagonal]
        rows, cols = [ids - start], [ids]
        for (weight, dest, center), size, stride in zip(paths, (nx, ny), (ny, 1), strict=True):
            i = ids // stride % size
            base = ids - i * stride
            for part in (0, 1):
                if polarization == "hz":
                    mid = center[part, i, 0]
                    eps = (flat[base + mid * stride] + flat[base + ((mid + 1) % size) * stride]) / 2
                    if np.any(eps == 0) or not np.isfinite(eps).all():
                        raise ValueError(
                            "Hz requires finite, nonzero edge-averaged relative permittivity"
                        )
                    values.append((weight[part, i] / eps[:, None] / EPSILON_0).ravel())
                else:
                    values.append((-weight[part, i] / MU_0).ravel())
                rows.append(np.repeat(ids - start, 2))
                cols.append((base[:, None] + stride * dest[part, i]).ravel())
        strip = coo_matrix(
            (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
            shape=(len(ids), n),
        ).tocsr()
        data[5 * start : 5 * stop] = strip.data
        columns[5 * start : 5 * stop] = strip.indices
    return csr_matrix((data, columns, np.arange(0, 5 * n + 1, 5, dtype=np.int32)), shape=(n, n))


class StreamedSystem(TiledSystem):
    """Visit subtrees depth first. Store only coarse separators on temporary disk."""

    def patch(self, region, *, recover=False):
        w, h = self.leaf
        history = []
        update = split = None
        while True:
            update, record = self.condense(w, h, split, update, region)
            if recover:
                history.append(record)
            del record
            if (w, h) == region[2:]:
                return update, history
            if h == region[3] or (w < region[2] and w <= h):
                w *= 2
                split = 0
            else:
                h *= 2
                split = 1

    def subtree(self, region, folder, records):
        x, y, w, h = region
        tw, th = (n // 4 for n in self.grid.shape)
        if (w, h) == (tw, th):
            records.append((region, None))
            return self.patch(region)[0][0]
        split = 0 if h == th or (w > tw and w > h) else 1
        dw, dh = (w // 2, h) if split == 0 else (w, h // 2)
        shift = np.array([[w - dw], [h - dh]])
        children = [
            self.subtree((x, y, dw, dh), folder, records),
            self.subtree((x + w - dw, y + h - dh, dw, dh), folder, records),
        ]
        k, points, lookup = layout(w, h, split)
        size = points.shape[1]
        origin = np.array([[x], [y]], dtype=np.int32)
        ids = self.grid[tuple((points + origin) % np.array(self.grid.shape)[:, None])]
        if children[0].is_cuda and w == 2 * tw:
            torch.cuda.empty_cache()
        block = children[0].new_zeros((size, size + self.nr))
        self.insert(block[None], ids[None, :k], origin, lookup)
        for j in (1, 0):
            child = children.pop()
            dest = self.tensor(lookup[tuple(border(dw, dh) + j * shift)])
            cols = torch.cat([dest, torch.arange(size, size + self.nr, device=self.device)])
            for start in range(0, len(dest), 512):
                rows = slice(start, start + 512)
                block[dest[rows, None], cols] += child[rows]
            del child
        solved = torch.linalg.solve(block[:k, :k], block[:k, k:])
        file = folder / f"separator-{len(records)}.npy"
        np.save(file, solved.cpu().numpy(), allow_pickle=False)
        records.append((ids, file))
        for start in range(k, size, 512):
            rows = slice(start, start + 512)
            block[rows, k:].addmm_(block[rows, :k], solved, alpha=-1)
        return block[k:, k:].contiguous()

    def close(self, folder, records):
        # Two half-domains. Identify their periodic edges before the final
        # solve so that neither a doubled perimeter nor a full-grid front is needed.
        w, h = self.grid.shape[0] // 2, self.grid.shape[1]
        ids = np.r_[self.grid[0], self.grid[w], self.grid[1:w, 0], self.grid[w + 1 :, 0]]
        valid = np.flatnonzero(ids < self.n)
        physical = ids[valid]
        sparse = self.matrix[physical][:, physical].tocoo()
        root = torch.zeros(
            (len(ids), len(ids) + self.nr), device=self.device, dtype=torch.complex128
        )
        root.diagonal().fill_(1)
        root[self.tensor(valid[sparse.row]), self.tensor(valid[sparse.col])] = self.tensor(
            sparse.data
        )
        root[self.tensor(valid), len(ids) :] = self.tensor(self.rhs[physical])
        left, right = slice(1, h), slice(h + 1, 2 * h)
        offsets = np.cumsum([0, h - 1, w - 1, h - 1, w - 1])
        pieces = [slice(a, b) for a, b in pairwise(offsets)]
        for side in range(2):
            update = self.subtree((side * w, 0, w, h), folder, records)
            bottom = slice(2 * h + side * (w - 1), 2 * h + (side + 1) * (w - 1))
            edges = [left, bottom, right, bottom]
            for i, rows in enumerate(edges):
                part = update[pieces[i]]
                for j, cols in enumerate(edges):
                    root[rows, cols] += part[:, pieces[j]]
                root[rows, len(ids) :] += part[:, offsets[-1] :]
            del part, update
            # Do not split a released multi-GiB front into long-lived small tiles.
            if root.is_cuda:
                torch.cuda.empty_cache()
            left, right = right, left
        solution = torch.linalg.solve(root[:, : len(ids)], root[:, len(ids) :])
        del root
        field = solution.new_zeros((self.n + 1, self.nr))
        field[self.tensor(physical)] = solution[self.tensor(valid)]
        return field

    def solve(self, folder):
        w, h = self.leaf
        width, height = self.grid.shape
        if width < 4 * w or height < 4 * h:
            raise ValueError("Streamed solves require at least 20 cells per axis")
        records = []
        field = self.close(folder, records)
        for key, file in reversed(records):
            if file is None:
                update, history = self.patch(key, recover=True)
                del update
                self.recover(field, history)
                del history
            else:
                coeff = self.tensor(np.load(file, allow_pickle=False))
                self.recover(field, [(key[None], coeff[None])])
                del coeff
        return field[:-1].cpu().numpy()


@torch.no_grad()
def streamed_solve(matrix, rhs, shape, device="cuda", *, memory_fraction=None):
    """Solve CPU complex128 CSR and NumPy RHS columns using temporary separator files.

    The optional CUDA allocator cap is process-wide during the solve. Leave it
    unset in concurrent applications. Temporary files use the OS temp directory.
    """
    if memory_fraction is not None and not 0 < memory_fraction <= 1:
        raise ValueError("memory_fraction must be in (0, 1]")
    system = StreamedSystem(matrix, rhs, shape, device)
    # The WDDM allocator can retain evicted blocks beyond physical device capacity.
    # Limit the cache for this solve and restore the caller's limit afterwards.
    target = torch.device(device)
    limit = target.type == "cuda" and memory_fraction is not None
    if limit:
        previous = torch.cuda.memory.get_per_process_memory_fraction(target.index)
        torch.cuda.empty_cache()
        torch.cuda.memory.set_per_process_memory_fraction(
            min(previous, float(memory_fraction)), target.index
        )
    try:
        with TemporaryDirectory(prefix="ceviche-tiles-") as folder:
            return system.solve(Path(folder))
    finally:
        if limit:
            torch.cuda.empty_cache()
            torch.cuda.memory.set_per_process_memory_fraction(previous, target.index)
