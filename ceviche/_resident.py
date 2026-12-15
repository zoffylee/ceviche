"""Nested dissection with a reusable device-side scatter plan."""

from typing import NamedTuple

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

    def rhs(self, sources, extra=0):
        f = sources.new_zeros((self.count, self.size, sources.shape[-1] + extra))
        f[:, : self.k, : sources.shape[-1]] = sources[self.inside]
        return f

    def merge(self, a, f, child):
        if child is None:
            return
        ac, fc = child
        if self.k == self.size:
            # Identify both periodic copies of the last open edges.
            n = self.size - 1
            for i in (0, n):
                if a is not None:
                    a[:, 1:, 1:] += ac[:, i : i + n, :n] + ac[:, i : i + n, n:]
                f[:, 1:] += fc[:, i : i + n]
        else:
            for take, dest in self.links:
                if a is not None:
                    a[:, dest[:, None], dest] += ac[take]
                f[:, dest] += fc[take]

    def affected(self, changed, children):
        # Include incoming coefficients owned by rows on the open edges.
        dirty = changed[self.inside].any(1) | changed[self.border].any(1)
        if children is not None:
            if self.k == self.size:
                dirty |= children
            for take, _ in self.links:
                dirty |= children[take]
        return dirty

    def observations(self, probes, child, extra=0):
        rows = probes.new_zeros((self.count, len(probes) + extra, self.size))
        rows[:, : len(probes), : self.k] = probes[:, self.inside].permute(1, 0, 2)
        if child is not None:
            if self.k == self.size:
                n = self.size - 1
                rows[:, :, 1:] += child[:, :, :n] + child[:, :, n:]
            else:
                for take, dest in self.links:
                    rows[:, :, dest] += child[take]
        return rows

    def project(self, probes, child, transfer, solution, tape=None):
        """Eliminate the interior columns of the augmented observation rows."""
        rows = self.observations(probes, child)
        interior = rows[:, :, : self.k]
        if tape is not None:
            tape.extend((solution, interior.clone()))
        # Cb <- Cb - Ci Aii^-1 Aib. Accumulate the negative Schur complement
        # of the output/source corner directly, summed over disjoint interiors.
        contribution = (interior @ solution).sum(0)
        boundary = None if transfer is None else rows[:, :, self.k :] - interior @ transfer
        return boundary, contribution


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


class Factors(NamedTuple):
    """Source-independent data for a batch of condensed fronts."""

    lu: torch.Tensor
    pivots: torch.Tensor
    transfer: torch.Tensor
    coupling: torch.Tensor
    schur: torch.Tensor

    @staticmethod
    def build(a, k):
        lu, pivots, info = torch.linalg.lu_factor_ex(a[:, :k, :k])
        if info.any():
            raise ArithmeticError("Singular grid block")
        coupling = a[:, k:, :k].clone()
        transfer = (
            torch.linalg.lu_solve(lu, pivots, a[:, :k, k:])
            if k < a.shape[1]
            else a.new_empty((len(a), k, 0))
        )
        # Form the difference in one allocation. Open-edge blocks can
        # dominate the workspace near the top of the tree.
        schur = torch.baddbmm(a[:, k:, k:], coupling, transfer, alpha=-1)
        return Factors(lu, pivots, transfer, coupling, schur)

    def update(self, ids, a, k):
        new = Factors.build(a[ids], k)
        for stored, delta in zip(self, new, strict=True):
            stored.index_copy_(0, ids, delta)


class ResidentSystem:
    """All numerical data and reusable indices live on the selected Torch device."""

    def __init__(self, shape, columns):
        self.columns = columns
        self.fronts = list(_fronts(shape, columns.device))
        self.transpose = 5 * columns + columns.new_tensor([0, 2, 1, 4, 3])
        self.snapshots = {}

    def solve(self, values, rhs, adjoint, options, stats, projections=None, tape=None):
        shared_adjoint = adjoint and options.share_factors
        if adjoint and not shared_adjoint:
            values = values.flatten()[self.transpose].conj()
        flat = values.flatten()
        b = rhs.flatten(1).T
        sources = torch.cat((b, b.new_zeros((1, b.shape[1]))))
        child = None
        history = []
        observation = None
        if projections is not None:
            probes = torch.cat((projections, projections.new_zeros((len(projections), 1))), dim=1)
            response = b.new_zeros((len(probes), b.shape[1]))
            ok = torch.ones((), dtype=torch.bool, device=b.device)
        # Remove the entry while modifying factors. Never reuse a partial update
        # after a failed factorization or residual check.
        key = adjoint and not shared_adjoint
        cached = self.snapshots.pop(key, None)
        hit = cached is not None and torch.equal(cached[0], values)
        if not hit and not options.reuse_fixed:
            cached = None
        factors = [] if cached is None else cached[1]
        dirty = changed = None
        if cached is not None and not hit:
            changed = (cached[0] != values).any(1)
            changed = torch.cat((changed, changed.new_zeros(1)))
        stats.update(blocks_factored=0, blocks_reused=0, recovered_fields=0)
        for level, front in enumerate(self.fronts):
            ids = None
            if changed is not None:
                dirty = front.affected(changed, dirty)
                ids = dirty.nonzero().flatten()
            count = 0 if hit else front.count if ids is None else ids.numel()
            stats["blocks_factored"] += count
            stats["blocks_reused"] += front.count - count
            use_lu_check = hit and not options.reuse_fixed and projections is not None
            a = (
                front.matrix(flat)
                if count or (projections is not None and not use_lu_check)
                else None
            )
            f = front.rhs(sources)
            front.merge(a, f, child)
            child = None
            k = front.k
            transfer = None
            if options.reuse_fixed or options.share_factors:
                if count and ids is None:
                    factors.append(Factors.build(a, k))
                elif count:
                    factors[level].update(ids, a, k)
                factor = factors[level]
                if shared_adjoint:
                    # S^H = Abb^H - (Aii^-1 Aib)^H Abi^H. Defer the
                    # interior adjoint solve until boundary values are known.
                    if k == front.size:
                        solution = torch.linalg.lu_solve(factor.lu, factor.pivots, f, adjoint=True)
                    else:
                        solution = f[:, :k].clone()
                        child = (factor.schur, f[:, k:] - factor.transfer.mH @ solution)
                else:
                    solution = torch.linalg.lu_solve(factor.lu, factor.pivots, f[:, :k])
                if not shared_adjoint and k != front.size:
                    transfer = factor.transfer
                    child = (factor.schur, f[:, k:] - factor.coupling @ solution)
                if not options.reuse_fixed and count:
                    # Only the next level needs the Schur complement.
                    factors[level] = factor._replace(schur=flat.new_empty(0))
                del factor
            elif k == front.size:
                solution = _solve(a, f)
            else:
                assert a is not None
                solved = _solve(a[:, :k, :k], torch.cat((a[:, :k, k:], f[:, :k]), dim=2))
                transfer, solution = solved.split([front.size - k, b.shape[1]], dim=2)
                child = (a[:, k:, k:] - a[:, k:, :k] @ transfer, f[:, k:] - a[:, k:, :k] @ solution)
            if projections is not None:
                # Without volume recovery there is no global field residual.
                # Check the local right-hand sides including the final separator.
                if use_lu_check:
                    lu, pivots = factors[level][:2]
                    p, lower, upper = torch.lu_unpack(lu, pivots)
                    residual = p @ (lower @ (upper @ solution)) - f[:, :k]
                else:
                    assert a is not None
                    residual = a[:, :k, :k] @ solution - f[:, :k]
                error = torch.linalg.vector_norm(residual, dim=1)
                bound = options.atol + options.rtol * torch.linalg.vector_norm(f[:, :k], dim=1)
                ok &= (torch.isfinite(error) & (error <= bound)).all()
                observation, partial = front.project(probes, observation, transfer, solution, tape)
                response.add_(partial)
            elif k != front.size:
                history.append((front, transfer, solution))
            # Drop the assembled front before allocating the next batch.
            del a
        if projections is not None:
            if not (ok & torch.isfinite(response).all()):
                raise RuntimeError("APF local residual or finite response check failed")
            result = response
        else:
            result = self.recover(sources, history, solution, factors if shared_adjoint else None)
            if shared_adjoint:
                values_for_residual = flat[self.transpose].conj()
            else:
                values_for_residual = values
            residual = (values_for_residual[:, :, None] * result[self.columns]).sum(1) - b
            error = torch.linalg.vector_norm(residual, dim=0)
            bound = options.atol + options.rtol * torch.linalg.vector_norm(b, dim=0)
            if not (torch.isfinite(error) & (error <= bound)).all():
                raise RuntimeError("Resident grid residual exceeds tolerance")
            stats["recovered_fields"] = len(rhs)
            result = result.T.reshape(rhs.shape)
        if options.reuse_fixed or options.share_factors:
            self.snapshots[key] = (values.clone(), factors)
        return result

    def recover(self, sources, history, solution, adjoint_factors=None):
        field = torch.zeros_like(sources)
        for level, (front, transfer, local) in reversed(
            list(enumerate(history + [(self.fronts[-1], None, solution)]))
        ):
            if adjoint_factors is not None and level < len(history):
                factor = adjoint_factors[level]
                rhs = local - factor.coupling.mH @ field[front.border]
                local = torch.linalg.lu_solve(factor.lu, factor.pivots, rhs, adjoint=True)
            elif transfer is not None:
                local = local - transfer @ field[front.border]
            valid = front.valid
            field[front.inside[valid]] = local[valid]
        return field[:-1]
