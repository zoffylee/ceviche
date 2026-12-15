"""First-order implicit derivatives for hybrid tiled Maxwell solves."""

import numpy as np
import torch

from ._resident import ResidentSystem
from ._stencil import StencilCache
from .constants import EPSILON_0, MU_0
from .derivatives import derivative_entries, forward_edge_mean
from .tensor import to_numpy
from .tiled import assemble_strips, streamed_solve, tiled_solve


class GridOperator:
    """Fixed geometry, without keeping the full-grid COO products on the GPU."""

    def __init__(self, simulation, polarization):
        self.options = simulation.solver_options
        self.polarization = polarization
        self.omega, self.dl = simulation.omega, simulation.dL
        self.pml = simulation.npml
        self.phases = (simulation.bloch_x, simulation.bloch_y)
        self.stats = {}
        self.cache = None
        self.resident = None
        if simulation.complex_dtype != torch.complex128:
            raise ValueError("Grid methods require float64 or complex128 material")
        minimum = 20 if self.options.method == "streamed" else 5
        if min(simulation.shape) < minimum:
            raise ValueError(f"{self.options.method} requires at least {minimum} cells per axis")
        self.derivatives = []
        for axis, size in enumerate(simulation.shape):
            entries = derivative_entries(
                self.omega,
                (size, 1),
                (self.pml[axis], 0),
                self.dl,
                (self.phases[axis], 0.0),
                device=simulation.device,
                dtype=simulation.complex_dtype,
                polarization=polarization,
            )
            for weights, _ in entries[:2]:
                self.derivatives.append(
                    weights.reshape(2, size, 1) if axis == 0 else weights.reshape(2, 1, size)
                )

    def diff(self, index, z):
        # Same diagonal and neighbor coefficients as derivative_entries, including Bloch seams.
        diagonal, neighbor = self.derivatives[index]
        shift = -1 if index % 2 == 0 else 1
        return diagonal * z + neighbor * torch.roll(z, shift, index // 2 - 2)

    def fields(self, eps, z):
        iw = 1j * self.omega
        if self.polarization == "ez":
            return -self.diff(3, z) / (iw * MU_0), self.diff(1, z) / (iw * MU_0), z
        xx, yy = forward_edge_mean(eps, 1), forward_edge_mean(eps, 0)
        return (
            self.diff(2, z) / (iw * EPSILON_0 * xx),
            -self.diff(0, z) / (iw * EPSILON_0 * yy),
            z,
        )

    def material_term(self, eps, z):
        """Only the terms of A(eps) z that depend on the material."""
        if self.polarization == "ez":
            return -EPSILON_0 * self.omega**2 * eps * z
        xx, yy = forward_edge_mean(eps, 1), forward_edge_mean(eps, 0)
        return (self.diff(1, self.diff(0, z) / yy) + self.diff(3, self.diff(2, z) / xx)) / EPSILON_0

    def material_gradient(self, eps, x, adjoint):
        # In streamed mode only retain one source's derivative intermediates.
        batch = 1 if self.options.method == "streamed" else len(x)
        grad_eps = torch.zeros_like(eps)
        for start in range(0, len(x), batch):
            section = slice(start, start + batch)
            pullback = torch.func.vjp(lambda e, z=x[section]: self.material_term(e, z), eps)[1]
            grad_eps.sub_(pullback(adjoint[section])[0])
            del pullback
        return grad_eps

    def projection_factors(self, eps, rhs, probes):
        # A newer forward call may have replaced the snapshot before backward.
        assert self.resident is not None and self.cache is not None
        cached = self.resident.snapshots.get(False)
        if cached is None or not torch.equal(cached[0], self.cache.update(eps)):
            self.solve(eps, rhs, False, probes)
        else:
            self.stats.clear()
            self.stats.update(
                rows_updated=0,
                blocks_factored=0,
                blocks_reused=sum(f.count for f in self.resident.fronts),
                recovered_fields=0,
            )
        return self.resident.snapshots[False][1]

    def solve(self, eps, rhs, adjoint, projections=None, tape=None):
        self.stats.clear()
        if not torch.isfinite(rhs).all():
            raise ValueError("Nonfinite grid source")
        if self.options.method == "resident":
            with torch.inference_mode(False), torch.no_grad():
                if self.cache is None:
                    self.cache = StencilCache(self, eps.shape, eps.device, csr=False)
                if self.resident is None:
                    self.resident = ResidentSystem(eps.shape, self.cache.columns)
                values = self.cache.update(eps)
                self.stats["rows_updated"] = self.cache.rows_updated
                return self.resident.solve(
                    values, rhs, adjoint, self.options, self.stats, projections, tape
                )
        if self.options.cache_assembly:
            with torch.inference_mode(False), torch.no_grad():
                if self.cache is None:
                    self.cache = StencilCache(self, eps.shape, "cpu", csr=True)
                self.cache.update(eps)
                self.stats["rows_updated"] = self.cache.rows_updated
                a = self.cache.matrix
                assert a is not None
        else:
            a = assemble_strips(
                to_numpy(eps),
                self.omega,
                self.dl,
                self.pml,
                polarization=self.polarization,
                phases=self.phases,
            )
        if adjoint:
            a = a.getH().tocsr()
        b = to_numpy(rhs).reshape(len(rhs), -1).T
        if self.options.method == "streamed":
            x = streamed_solve(
                a, b, eps.shape, device=eps.device, memory_fraction=self.options.memory_fraction
            )
        else:
            x = tiled_solve(a, b, eps.shape, device=eps.device)
        for source, solution in zip(b.T, x.T, strict=True):
            residual = np.linalg.norm(a @ solution - source)
            bound = self.options.atol + self.options.rtol * np.linalg.norm(source)
            if not np.isfinite(residual) or residual > bound:
                raise RuntimeError(f"Grid solve residual {residual:.3e} exceeds {bound:.3e}")
        return torch.as_tensor(x.T.reshape(rhs.shape), device=rhs.device)


class GridSolve(torch.autograd.Function):
    """Differentiate A x = b without recording elimination or host transfers."""

    @staticmethod
    def forward(eps, rhs, grid, adjoint):
        return grid.solve(eps, rhs, adjoint)

    @staticmethod
    def setup_context(ctx, inputs, output):
        eps, _, ctx.grid, _ = inputs
        ctx.save_for_backward(eps, output)
        ctx.save_for_forward(eps, output)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        eps, x = ctx.saved_tensors
        adjoint = GridSolve.apply(eps, grad_output, ctx.grid, True)
        grad_eps = None
        if ctx.needs_input_grad[0]:
            grad_eps = ctx.grid.material_gradient(eps, x, adjoint)
        return grad_eps, adjoint, None, None

    @staticmethod
    def jvp(ctx, *grad_inputs):
        d_eps, d_rhs, _grid, _adjoint = grad_inputs
        eps, x = ctx.saved_tensors
        rhs = torch.zeros_like(x) if d_rhs is None else d_rhs
        if d_eps is not None:
            change = torch.func.jvp(lambda e: ctx.grid.material_term(e, x), (eps,), (d_eps,))[1]
            rhs = rhs - change
        return GridSolve.apply(eps, rhs, ctx.grid, False)


class GridProjection(torch.autograd.Function):
    """APF primal with selectable first-order pullbacks."""

    @staticmethod
    def forward(eps, rhs, probes, grid, mask, gradient, group_size):
        tape = [] if gradient == "schur" else None
        result = grid.solve(eps, rhs, False, probes, tape)
        return (result, *tape) if tape is not None else result

    @staticmethod
    def setup_context(ctx, inputs, output):
        eps, rhs, probes, ctx.grid, mask, ctx.gradient, ctx.group_size = inputs
        tape = output[1:] if ctx.gradient == "schur" else ()
        ctx.aux = len(tape)
        if tape:
            ctx.mark_non_differentiable(*tape)
            ctx.set_materialize_grads(False)
        ctx.save_for_backward(eps, rhs, probes, mask, *tape)
        ctx.save_for_forward(eps, rhs, probes)

    @staticmethod
    def _full(grid, eps, rhs, probes):
        field = GridSolve.apply(eps, rhs, grid, False)
        return probes @ field.flatten(1).T

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output, *_aux):
        eps, rhs, probes, mask, *saved = ctx.saved_tensors
        need_eps, need_rhs, need_probes = ctx.needs_input_grad[:3]
        if need_eps and not (need_rhs or need_probes) and ctx.gradient != "implicit":
            from ._apf import augmented_gradient, local_gradient

            if mask is None and ctx.gradient in ("local", "augmented", "rectangular"):
                mask = torch.ones_like(eps, dtype=torch.bool)
            grid = ctx.grid
            factors = grid.projection_factors(eps, rhs, probes)
            args = (grid, eps, mask, rhs, probes, grad_output, factors)
            if ctx.gradient in ("schur", "schur_replay"):
                from ._schur import schur_gradient

                grad = schur_gradient(grid, eps, rhs, probes, grad_output, factors, saved)
            elif ctx.gradient == "local":
                grad = local_gradient(*args)
            else:
                grad = augmented_gradient(*args, ctx.group_size, ctx.gradient == "rectangular")
            if not torch.isfinite(grad).all():
                raise RuntimeError("Nonfinite APF material derivative")
            grid.stats["gradient"] = ctx.gradient
            return grad, None, None, None, None, None, None
        # The primal is required for material and probe derivatives. Source
        # derivatives alone require just the adjoint with RHS C^H grad_output.
        field = adjoint = grad_eps = grad_probes = None
        if need_eps or need_probes:
            field = GridSolve.apply(eps, rhs, ctx.grid, False)
        if need_eps or need_rhs:
            load = (probes.mH @ grad_output).T.reshape_as(rhs)
            adjoint = GridSolve.apply(eps, load, ctx.grid, True)
        if need_eps:
            grad_eps = ctx.grid.material_gradient(eps, field, adjoint)
        if need_probes:
            assert field is not None
            grad_probes = grad_output @ field.flatten(1).conj()
        ctx.grid.stats["gradient"] = "implicit"
        return grad_eps, adjoint if need_rhs else None, grad_probes, None, None, None, None

    @staticmethod
    def jvp(ctx, *grad_inputs):
        args = ctx.saved_tensors
        tangents = tuple(
            torch.zeros_like(x) if d is None else d
            for x, d in zip(args, grad_inputs[:3], strict=True)
        )
        change = torch.func.jvp(lambda *xs: GridProjection._full(ctx.grid, *xs), args, tangents)[1]
        return (change, *(None,) * ctx.aux) if ctx.aux else change
