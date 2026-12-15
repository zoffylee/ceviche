"""Differentiable frequency-domain Maxwell solvers using Torch tensors."""

import math
from abc import ABC, abstractmethod

import torch

from .constants import EPSILON_0, MU_0
from .derivatives import derivative_entries, forward_edge_mean, product_pattern
from .solvers import GRID_METHODS, SolverOptions, matvec, sparse_solve
from .tensor import as_tensor, complex_dtype, real_dtype


class fdfd(ABC):
    _polarization = None

    def __init__(
        self,
        omega,
        dL,
        eps_r,
        npml,
        bloch_phases=None,
        *,
        device=None,
        dtype=None,
        solver_options=None,
    ):
        # A precision override must preserve the loss/gain part of epsilon,
        # just as replacing eps_r on an existing simulation does.
        material = as_tensor(eps_r, device=device)
        if dtype is not None:
            material = material.to(complex_dtype(dtype) if material.is_complex() else dtype)
        if material.ndim != 2 or min(material.shape) < 1:
            raise ValueError("FDFD requires a non-empty 2D permittivity grid")
        if not math.isfinite(omega) or omega <= 0 or not math.isfinite(dL) or dL <= 0:
            raise ValueError("omega and dL must be positive finite scalars")
        if len(npml) != 2 or any(
            int(p) != p or p < 0 or 2 * p > n for p, n in zip(npml, material.shape)
        ):
            raise ValueError("npml must contain two nonnegative widths fitting the grid")
        self.omega, self.dL = omega, dL
        self.device = material.device
        self.dtype = real_dtype(material.dtype)
        self.complex_dtype = complex_dtype(material.dtype)
        self.shape = tuple(material.shape)
        self.Nx, self.Ny = self.shape
        self.N = material.numel()
        self.npml = tuple(npml)
        self.bloch_x, self.bloch_y = (tuple(bloch_phases or []) + (0.0, 0.0))[:2]
        self.solver_options = solver_options or SolverOptions(
            rtol=1e-10 if self.dtype == torch.float64 else 1e-5
        )
        self.eps_r = material
        self._grid_operator = None
        if self.solver_options.method in GRID_METHODS:
            from ._grid_solve import GridOperator

            if type(self) not in (fdfd_ez, fdfd_hz):
                raise ValueError(
                    "Grid methods require the standard single-frequency Hz or Ez stencil"
                )
            self._grid_operator = GridOperator(self, self._polarization)
            return
        self._derivatives = derivative_entries(
            omega,
            self.shape,
            npml,
            dL,
            (self.bloch_x, self.bloch_y),
            device=self.device,
            dtype=self.complex_dtype,
            polarization=self._polarization or "ez",
        )
        self.Dxf, self.Dxb, self.Dyf, self.Dyb = [
            torch.sparse_coo_tensor(i, v, (self.N, self.N)).coalesce() for v, i in self._derivatives
        ]
        for name, (values, indices) in zip(["Dxf", "Dxb", "Dyf", "Dyb"], self._derivatives):
            setattr(self, f"entries_{name}", values)
            setattr(self, f"indices_{name}", indices)
        self._ez_x = product_pattern(self._derivatives[0], self._derivatives[1], self.N)
        self._ez_y = product_pattern(self._derivatives[2], self._derivatives[3], self.N)
        self._hz_x = product_pattern(self._derivatives[1], self._derivatives[0], self.N)
        self._hz_y = product_pattern(self._derivatives[3], self._derivatives[2], self.N)
        diagonal = torch.arange(self.N, device=self.device)
        self._diagonal = torch.stack((diagonal, diagonal))

    @property
    def grid_stats(self):
        """Counters for the latest grid solve, which can be an adjoint solve."""
        return {} if self._grid_operator is None else dict(self._grid_operator.stats)

    @property
    def eps_r(self):
        return self._eps_r

    @eps_r.setter
    def eps_r(self, value):
        material = as_tensor(value, device=self.device)
        if tuple(material.shape) != self.shape:
            raise ValueError("Changing grid shape requires a new simulation")
        self._eps_r = material.to(self.complex_dtype if material.is_complex() else self.dtype)

    def _mult(self, index, x):
        values, indices = self._derivatives[index]
        return matvec(values, indices, x)

    def _grid_to_vec(self, grid):
        return as_tensor(grid, device=self.device, dtype=self.complex_dtype).flatten()

    def _vec_to_grid(self, vec):
        return vec.reshape(self.shape)

    def fields_on_yee(self, fields):
        """Reindex a solve result to the electric-edge Yee convention used by Meep.

        The tuple order, leading batch or frequency axes, primary field and
        phasor convention stay unchanged. No interpolation, material smoothing
        or unit conversion is performed. Apply this once to raw solve outputs.
        """
        if len(fields) != 3 or any(
            f.shape != fields[2].shape or tuple(f.shape[-2:]) != self.shape for f in fields
        ):
            raise ValueError("Expected three matching fields with trailing axes (Nx, Ny)")
        hz = self._polarization == "hz"

        def reindex(field, axis, angle):
            # Hz: raw edge j is the Meep edge j+1. Ez: raw edge j is j-1.
            # Across the seam use F(j+N) = exp(i*angle) F(j).
            phase = torch.as_tensor(angle, dtype=torch.float64, device=field.device)
            factor = torch.exp((-1j if hz else 1j) * phase).to(field.dtype)
            length = field.shape[axis]
            if hz:
                seam = field.narrow(axis, length - 1, 1) * factor
                return torch.cat((seam, field.narrow(axis, 0, length - 1)), dim=axis)
            seam = field.narrow(axis, 0, 1) * factor
            return torch.cat((field.narrow(axis, 1, length - 1), seam), dim=axis)

        return (
            reindex(fields[0], -1, self.bloch_y),
            reindex(fields[1], -2, self.bloch_x),
            fields[2],
        )

    def _grid_average_2d(self, eps):
        eps = eps.reshape(self.shape)
        return forward_edge_mean(eps, 1).flatten(), forward_edge_mean(eps, 0).flatten()

    def _Ez_to_Hx_Hy(self, ez):
        return -self._mult(3, ez) / (1j * self.omega * MU_0), self._mult(1, ez) / (
            1j * self.omega * MU_0
        )

    @abstractmethod
    def _make_A(self, eps: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Assemble COO values and indices for the polarization's system."""
        raise NotImplementedError

    @abstractmethod
    def _fields(self, field: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Recover the three field components from the solved polarization."""
        raise NotImplementedError

    def solve(self, source_z):
        source = as_tensor(source_z, device=self.device, dtype=self.complex_dtype)
        if tuple(source.shape) != self.shape:
            raise ValueError(f"Source shape must be {self.shape}")
        if self._grid_operator is not None:
            return tuple(component[0] for component in self.solve_many(source[None]))
        values, indices = self._make_A(self.eps_r.flatten())
        field = sparse_solve(
            values, indices, 1j * self.omega * source.flatten(), options=self.solver_options
        )
        return tuple(self._vec_to_grid(f) for f in self._fields(field))

    def solve_many(self, sources_z):
        """Solve (sources, Nx, Ny) at one frequency, returning three stacked fields.

        The tiled and streamed methods share a factorization across source columns.
        Other solvers retain their single-source execution.
        """
        if self._polarization is None:
            raise ValueError("solve_many supports single-frequency Hz and Ez only")
        sources = as_tensor(sources_z, device=self.device, dtype=self.complex_dtype)
        if sources.ndim != 3 or not len(sources) or tuple(sources.shape[1:]) != self.shape:
            raise ValueError(f"Expected a nonempty batch of sources with shape {self.shape}")
        if self._grid_operator is None:
            return tuple(
                torch.stack(parts) for parts in zip(*(self.solve(s) for s in sources), strict=True)
            )
        from ._grid_solve import GridSolve

        field = GridSolve.apply(self.eps_r, 1j * self.omega * sources, self._grid_operator, False)
        return self._grid_operator.fields(self.eps_r, field)

    def project(
        self,
        sources_z,
        projections,
        *,
        direct=None,
        design_mask=None,
        gradient="implicit",
        group_size=32,
    ):
        """Return C A^-1 B - D by augmented partial factorization (resident only).

        Sources and linear observation rows have shape (count, Nx, Ny).
        B contains the usual 1j*omega source factor. C acts on the primary
        field without implicit conjugation. D has shape (outputs, inputs).
        A boolean design_mask freezes material outside its support, including
        for JVPs. gradient="local" uses shared factors to restrict back substitution.
        "augmented" and "rectangular" group sparse derivative terms. "schur"
        saves condensed loads, "schur_replay" recomputes them during backward.
        These alternatives require share_factors and fixed sources and probes.
        """
        if self.solver_options.method != "resident" or self._grid_operator is None:
            raise ValueError("project requires method='resident'")
        from ._grid_solve import GridProjection

        def batch(value, name):
            data = as_tensor(value, device=self.device, dtype=self.complex_dtype)
            if data.ndim != 3 or not len(data) or tuple(data.shape[1:]) != self.shape:
                raise ValueError(f"Expected nonempty {name} with shape (count, Nx, Ny)")
            return data

        sources = batch(sources_z, "sources")
        probes = batch(projections, "projections").flatten(1)
        if not torch.isfinite(probes).all():
            raise ValueError("Nonfinite projections")
        if direct is not None:
            direct = as_tensor(direct, device=self.device, dtype=self.complex_dtype)
            if direct.shape != (len(probes), len(sources)) or not torch.isfinite(direct).all():
                raise ValueError("Expected finite direct term with shape (outputs, inputs)")
        if type(group_size) is not int or group_size < 1:
            raise ValueError("group_size must be a positive integer")
        if gradient not in (
            "implicit",
            "local",
            "augmented",
            "rectangular",
            "schur",
            "schur_replay",
        ):
            raise ValueError("Unknown projection gradient")
        if gradient != "implicit" and not self.solver_options.share_factors:
            raise ValueError("This gradient requires share_factors=True")
        eps = self.eps_r
        if design_mask is not None:
            design_mask = torch.as_tensor(design_mask, device=self.device)
            if design_mask.shape != eps.shape or design_mask.dtype != torch.bool:
                raise ValueError("design_mask must be boolean and match the material shape")
            eps = torch.where(design_mask, eps, eps.detach())
        if gradient == "schur" and not torch.is_grad_enabled():
            gradient = "schur_replay"
        response = GridProjection.apply(
            eps,
            1j * self.omega * sources,
            probes,
            self._grid_operator,
            design_mask,
            gradient,
            group_size,
        )
        if gradient == "schur":
            response = response[0]
        return response if direct is None else response - direct


class fdfd_ez(fdfd):
    _polarization = "ez"

    def _make_A(self, eps):
        vx, ix, _ = self._ez_x
        vy, iy, _ = self._ez_y
        return torch.cat((-EPSILON_0 * self.omega**2 * eps, -vx / MU_0, -vy / MU_0)), torch.cat(
            (self._diagonal, ix, iy), dim=1
        )

    def _fields(self, field):
        return (*self._Ez_to_Hx_Hy(field), field)


class fdfd_hz(fdfd):
    """Hz solver using the arithmetic mean of relative permittivity at each Yee edge."""

    _polarization = "hz"

    def _make_A(self, eps):
        xx, yy = self._grid_average_2d(eps)
        if ((xx == 0) | (yy == 0) | ~torch.isfinite(xx) | ~torch.isfinite(yy)).any():
            raise ValueError("Hz requires finite, nonzero edge-averaged relative permittivity")
        vx, ix, kx = self._hz_x
        vy, iy, ky = self._hz_y
        diagonal = torch.full_like(eps, MU_0 * self.omega**2)
        return torch.cat((diagonal, vx / yy[kx] / EPSILON_0, vy / xx[ky] / EPSILON_0)), torch.cat(
            (self._diagonal, ix, iy), dim=1
        )

    def _fields(self, field):
        xx, yy = self._grid_average_2d(self.eps_r.flatten())
        ex = self._mult(2, field) / (1j * self.omega * EPSILON_0 * xx)
        ey = -self._mult(0, field) / (1j * self.omega * EPSILON_0 * yy)
        return ex, ey, field


class fdfd_mf_ez(fdfd_ez):
    _polarization = None

    def __init__(
        self, omega, dL, eps_r, omega_mod, delta, phi, Nsb, npml, bloch_phases=None, **kwargs
    ):
        super().__init__(omega, dL, eps_r, npml, bloch_phases, **kwargs)
        if int(Nsb) != Nsb or Nsb < 0:
            raise ValueError("Nsb must be a nonnegative integer")
        self.Nsb, self.omega_mod = int(Nsb), omega_mod
        self.delta, self.phi = delta, phi
        self._frequencies = (
            omega + torch.arange(-Nsb, Nsb + 1, device=self.device, dtype=self.dtype) * omega_mod
        )
        if not torch.isfinite(self._frequencies).all() or (self._frequencies == 0).any():
            raise ValueError("Sideband frequencies must be finite and nonzero")
        # Share the graph and all unstretched weights. In PML, coordinate
        # stretching depends on the actual sideband angular frequency.
        center = (self._ez_x[0], self._ez_y[0], self._derivatives[1][0], self._derivatives[3][0])
        self._bands = [
            center if k == self.Nsb or not any(self.npml) else self._band_weights(w)
            for k, w in enumerate(self._frequencies)
        ]

    def _band_weights(self, omega):
        xf, xb, yf, yb = derivative_entries(
            omega,
            self.shape,
            self.npml,
            self.dL,
            (self.bloch_x, self.bloch_y),
            device=self.device,
            dtype=self.complex_dtype,
            polarization="ez",
        )
        return (
            product_pattern(xf, xb, self.N)[0],
            product_pattern(yf, yb, self.N)[0],
            xb[0],
            yb[0],
        )

    def _modulation(self):
        delta = as_tensor(self.delta, device=self.device, dtype=self.dtype)
        phi = as_tensor(self.phi, device=self.device, dtype=self.dtype)
        if delta.ndim != 3 or phi.shape != delta.shape or tuple(delta.shape[1:]) != self.shape:
            raise ValueError("delta and phi must have matching (harmonics, Nx, Ny) shapes")
        if delta.shape[0] > self.Nsb:
            raise ValueError("Nsb must be at least the number of modulation harmonics")
        return delta.flatten(1), phi.flatten(1)

    def _make_A(self, eps, delta=None, phi=None):
        if delta is None:
            delta, phi = self._modulation()
        elif phi is None:
            raise ValueError("phi is required when delta is supplied explicitly")
        m, n = 2 * self.Nsb + 1, self.N
        w = self._frequencies
        base_v = torch.cat([v for band in self._bands for v in band[:2]]) / (-MU_0)
        base_i = torch.cat((self._ez_x[1], self._ez_y[1]), dim=1)
        diagonal = torch.arange(m * n, device=self.device)
        values = [(-EPSILON_0 * w[:, None] ** 2 * eps[None, :]).flatten(), base_v]
        indices = [
            torch.stack((diagonal, diagonal)),
            torch.cat([base_i + k * n for k in range(m)], dim=1),
        ]
        for k in range(delta.shape[0]):
            shift = k + 1
            upper = -0.5 * EPSILON_0 * delta[k] * torch.exp(1j * phi[k])
            lower = -0.5 * EPSILON_0 * delta[k] * torch.exp(-1j * phi[k])
            values.extend(
                (
                    (w[:-shift, None] ** 2 * upper[None, :]).flatten(),
                    (w[shift:, None] ** 2 * lower[None, :]).flatten(),
                )
            )
            row = torch.arange((m - shift) * n, device=self.device)
            indices.extend(
                (torch.stack((row, row + shift * n)), torch.stack((row + shift * n, row)))
            )
        return torch.cat(values), torch.cat(indices, dim=1)

    def solve(self, source_z):
        m = 2 * self.Nsb + 1
        source = as_tensor(source_z, device=self.device, dtype=self.complex_dtype)
        if tuple(source.shape) != (m, *self.shape):
            raise ValueError(f"Multifrequency source shape must be {(m, *self.shape)}")
        values, indices = self._make_A(self.eps_r.flatten())
        rhs = (1j * self._frequencies[:, None] * source.reshape(m, self.N)).flatten()
        ez = sparse_solve(values, indices, rhs, options=self.solver_options).reshape(m, self.N)
        iw_mu = 1j * self._frequencies[:, None] * MU_0
        hx = (
            -torch.stack(
                [
                    matvec(band[3], self._derivatives[3][1], ez[k])
                    for k, band in enumerate(self._bands)
                ]
            )
            / iw_mu
        )
        hy = (
            torch.stack(
                [
                    matvec(band[2], self._derivatives[1][1], ez[k])
                    for k, band in enumerate(self._bands)
                ]
            )
            / iw_mu
        )
        return tuple(f.reshape(m, *self.shape) for f in (hx, hy, ez))
