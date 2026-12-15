"""Yee FDTD with checkpointed and reversible differentiation."""

import math

import torch
from torch.utils.checkpoint import checkpoint

from .constants import C_0, EPSILON_0
from .derivatives import forward_edge_mean
from .tensor import as_tensor, real_dtype

AXES = "xyz"
STATE_KEYS = tuple(
    prefix + axis for prefix in ["E", "H", "D", "ICE", "IH", "ICH", "ID"] for axis in AXES
)
PML_KEYS = STATE_KEYS[3:9]  # H and D, in component order


def curl(fields, axis, dl, forward):
    j, k = (axis + 1) % 3, (axis + 2) % 3
    if forward:
        return (
            torch.roll(fields[k], -1, j) - fields[k] - torch.roll(fields[j], -1, k) + fields[j]
        ) / dl
    return (fields[k] - torch.roll(fields[k], 1, j) - fields[j] + torch.roll(fields[j], 1, k)) / dl


class fdtd:
    # _publish assigns these fields from the complete time-stepping state.
    Ex: torch.Tensor
    Ey: torch.Tensor
    Ez: torch.Tensor
    Hx: torch.Tensor
    Hy: torch.Tensor
    Hz: torch.Tensor
    Dx: torch.Tensor
    Dy: torch.Tensor
    Dz: torch.Tensor
    ICEx: torch.Tensor
    ICEy: torch.Tensor
    ICEz: torch.Tensor
    IHx: torch.Tensor
    IHy: torch.Tensor
    IHz: torch.Tensor
    ICHx: torch.Tensor
    ICHy: torch.Tensor
    ICHz: torch.Tensor
    IDx: torch.Tensor
    IDy: torch.Tensor
    IDz: torch.Tensor

    def __init__(self, eps_r, dL, npml, *, device=None, dtype=None):
        eps = as_tensor(eps_r, device=device, dtype=dtype)
        if eps.is_complex():
            raise ValueError("FDTD currently supports real, positive permittivity")
        if eps.ndim > 3:
            raise ValueError("Batched FDTD grids are not implemented")
        eps = eps.reshape(*eps.shape, *((1,) * (3 - eps.ndim)))
        if min(eps.shape) < 1 or len(npml) != 3:
            raise ValueError("Expected a nonempty grid and three PML widths")
        if any(int(p) != p or p < 0 or 2 * p > n for p, n in zip(npml, eps.shape)):
            raise ValueError("PML widths must fit inside the grid")
        self.device, self.dtype = eps.device, real_dtype(eps.dtype)
        self.grid_shape = tuple(eps.shape)
        self.Nx, self.Ny, self.Nz = self.grid_shape
        self._dL = dL
        self._npml = tuple(npml)
        self._set_time_step()
        self._compute_sigmas()
        self.eps_r = eps

    @property
    def dL(self):
        return self._dL

    @dL.setter
    def dL(self, value):
        self._dL = value
        self._set_time_step()
        self._compute_sigmas()
        self.initialize_fields()

    @property
    def npml(self):
        return self._npml

    @npml.setter
    def npml(self, value):
        if len(value) != 3 or any(
            int(p) != p or p < 0 or 2 * p > n for p, n in zip(value, self.grid_shape)
        ):
            raise ValueError("PML widths must fit inside the grid")
        self._npml = tuple(value)
        self._compute_sigmas()
        self.initialize_fields()

    @property
    def eps_r(self):
        return self._eps_r

    @eps_r.setter
    def eps_r(self, value):
        eps = as_tensor(value, device=self.device)
        if eps.ndim < 3:
            eps = eps.reshape(*eps.shape, *((1,) * (3 - eps.ndim)))
        if eps.is_complex() or not torch.isfinite(eps).all() or (eps <= 0).any():
            raise ValueError("FDTD permittivity must be real, finite, and positive")
        if tuple(eps.shape) != self.grid_shape:
            raise ValueError("Changing grid shape requires a new simulation")
        self._eps_r = eps.to(self.dtype)
        self.eps_arr, self.N = self._eps_r.flatten(), self._eps_r.numel()
        self.initialize_fields()

    def _set_time_step(self, stability_factor=0.5):
        if not math.isfinite(self.dL) or self.dL <= 0 or not 0 < stability_factor <= 1:
            raise ValueError("Invalid grid spacing or stability factor")
        self.dt = self.dL / (math.sqrt(3) * C_0) * stability_factor

    def _compute_sigmas(self):
        shape = tuple(2 * n for n in self.grid_shape)
        sigmas = []
        for axis, width in enumerate(self.npml):
            sigma = torch.zeros(shape, dtype=self.dtype, device=self.device)
            for i in range(2 * width):
                value = 0.5 * EPSILON_0 / self.dt * (i / (2 * width)) ** 3
                for position in [2 * width - i + 1, 2 * self.grid_shape[axis] - 2 * width + i]:
                    selection = [slice(None)] * 3
                    selection[axis] = position
                    sigma[tuple(selection)] = value
            sigmas.append(sigma)
        self._sig_h = (
            sigmas[0][1::2, ::2, ::2],
            sigmas[1][::2, 1::2, ::2],
            sigmas[2][::2, ::2, 1::2],
        )
        self._sig_d = (
            sigmas[0][::2, 1::2, 1::2],
            sigmas[1][1::2, ::2, 1::2],
            sigmas[2][1::2, 1::2, ::2],
        )

    def _coefficients(self):
        coefficients = {}
        for prefix, sigmas, sign in [("H", self._sig_h, -1), ("D", self._sig_d, 1)]:
            for axis in range(3):
                own = sigmas[axis]
                sj, sk = sigmas[(axis + 1) % 3], sigmas[(axis + 2) % 3]
                denom = (
                    1 / self.dt
                    + (sj + sk) / (2 * EPSILON_0)
                    + sj * sk * self.dt / (4 * EPSILON_0**2)
                )
                coefficients[prefix + AXES[axis]] = (
                    (
                        1 / self.dt
                        - (sj + sk) / (2 * EPSILON_0)
                        - sj * sk * self.dt / (4 * EPSILON_0**2)
                    )
                    / denom,
                    sign * C_0 / denom,
                    sign * C_0 * self.dt * own / EPSILON_0 / denom,
                    -self.dt * sj * sk / EPSILON_0**2 / denom,
                )
        # curl(E) uses forward differences. E_i and D_i live half a cell
        # ahead of the material node along i, including the periodic seam.
        self.eps_xx, self.eps_yy, self.eps_zz = [
            forward_edge_mean(self.eps_r, axis) for axis in range(3)
        ]
        coefficients["eps"] = (self.eps_xx, self.eps_yy, self.eps_zz)
        return coefficients

    def initialize_fields(self):
        self._coeffs = self._coefficients()
        self._state = tuple(
            torch.zeros(self.grid_shape, device=self.device, dtype=self.dtype) for _ in STATE_KEYS
        )
        self.t_index = 0
        self._publish()

    def _publish(self):
        state = dict(zip(STATE_KEYS, self._state))
        for key, value in state.items():
            setattr(self, key, value)
        self.fields = {key: state[key] for key in STATE_KEYS[:9]}

    @staticmethod
    def _step(state, source, coefficients, spacing):
        old = dict(zip(STATE_KEYS, state))
        new = dict(old)
        e = [old["E" + a] for a in AXES]
        for i, a in enumerate(AXES):
            ce = curl(e, i, spacing, True)
            new["ICE" + a] = old["ICE" + a] + ce
            new["IH" + a] = old["IH" + a] + old["H" + a]
            c1, c2, c3, c4 = coefficients["H" + a]
            new["H" + a] = c1 * old["H" + a] + c2 * ce + c3 * new["ICE" + a] + c4 * new["IH" + a]
        h = [new["H" + a] for a in AXES]
        for i, a in enumerate(AXES):
            ch = curl(h, i, spacing, False)
            new["ICH" + a] = old["ICH" + a] + ch
            new["ID" + a] = old["ID" + a] + old["D" + a]
            c1, c2, c3, c4 = coefficients["D" + a]
            new["D" + a] = (
                c1 * old["D" + a] + c2 * ch + c3 * new["ICH" + a] + c4 * new["ID" + a] + source[i]
            )
            new["E" + a] = new["D" + a] / coefficients["eps"][i]
        return tuple(new[key] for key in STATE_KEYS)

    def forward(self, Jx=None, Jy=None, Jz=None):
        source = []
        for current in (Jx, Jy, Jz):
            value = (
                torch.zeros_like(self.eps_r) if current is None else self._source_tensor(current)
            )
            if value.ndim == 0:
                value = value.expand(self.grid_shape)
            if tuple(value.shape) != self.grid_shape:
                raise ValueError(f"Source shape must be {self.grid_shape}")
            source.append(value)
        self._state = self._step(self._state, source, self._coeffs, self.dL)
        self.t_index += 1
        self._publish()
        return self.fields

    def _source_tensor(self, current):
        value = as_tensor(current, device=self.device)
        if value.is_complex() or not torch.isfinite(value).all():
            raise ValueError("FDTD sources must be real and finite")
        return value.to(self.dtype)

    def run(self, sources, *, checkpoint_steps=0, reset=True, reversible=False):
        """Run a dict of Jx/Jy/Jz arrays shaped (steps, Nx, Ny, Nz).

        Checkpointing recomputes complete state segments, preserving the full
        gradient. With reversible=True, first-order reverse mode reconstructs
        the lossless interior and replays the PML. This requires reset=True
        and checkpoint_steps=0. Keep sources and coefficients intact until backward.
        """
        if not sources or set(sources) - {"Jx", "Jy", "Jz"}:
            raise ValueError("Provide one or more Jx/Jy/Jz source sequences")
        if int(checkpoint_steps) != checkpoint_steps or checkpoint_steps < 0:
            raise ValueError("checkpoint_steps must be a nonnegative integer")
        if reversible and (checkpoint_steps or not reset):
            raise ValueError("reversible=True requires reset=True and checkpoint_steps=0")
        inputs = {k: self._source_tensor(v) for k, v in sources.items()}
        first = next(iter(inputs.values()))
        if first.ndim != 4 or tuple(first.shape[1:]) != self.grid_shape:
            raise ValueError("Source sequences must have shape (steps, Nx, Ny, Nz)")
        if any(v.shape != first.shape for v in inputs.values()):
            raise ValueError("All source sequences must have matching shapes")
        if reset:
            self.initialize_fields()
        if reversible:
            if first.shape[0]:
                # Missing components are constant views, not dense time histories.
                empty = first.new_zeros(()).expand_as(first)
                currents = tuple(inputs.get("J" + a, empty) for a in AXES)
                args = (*self._coeffs["eps"], *currents)
                record = torch.is_grad_enabled() and any(t.requires_grad for t in args)
                self._state = _Reversible.apply(self, record, *args)
                self.t_index += first.shape[0]
            self._publish()
            return self.fields
        currents = torch.stack([inputs.get("J" + a, torch.zeros_like(first)) for a in AXES], dim=1)
        coefficients = self._coeffs
        spacing = self.dL

        def advance(*args):
            state, segment = args[:-1], args[-1]
            for source in segment:
                state = self._step(state, source, coefficients, spacing)
            return state

        step = int(checkpoint_steps) or max(1, first.shape[0])
        for start in range(0, first.shape[0], step):
            segment = currents[start : start + step]
            if checkpoint_steps and torch.is_grad_enabled():
                self._state = checkpoint(advance, *self._state, segment, use_reentrant=False)
            else:
                self._state = advance(*self._state, segment)
        self.t_index += first.shape[0]
        self._publish()
        return self.fields


def _pml_indices(sigmas):
    # Use the actual staggered conductivities, including edges and corners.
    x, y, z = sigmas
    return ((x != 0) | (y != 0) | (z != 0)).flatten().nonzero().flatten()


def _previous_state(state, source, coefficients, spacing, indices, traces, t):
    """Recover state t from t+1. Only the lossless cells use the inverse curl update."""
    if t == 0:
        return tuple(torch.zeros_like(field) for field in state)

    def restore(field, family, axis):
        index = indices[family]
        if index.numel():
            field = field.contiguous()
            field.view(-1).index_copy_(0, index, traces[family][t - 1, axis])
        return field

    new = dict(zip(STATE_KEYS, state))
    old = {}
    # Undo D before H. The old E, including its PML values, enters curl(E).
    h = [new["H" + a] for a in AXES]
    for i, a in enumerate(AXES):
        ch = curl(h, i, spacing, False)
        d = new["D" + a] - source[i] - coefficients["D" + a][1] * ch
        old["D" + a] = restore(d, 1, i)
        old["E" + a] = old["D" + a] / coefficients["eps"][i]
        old["ICH" + a] = new["ICH" + a] - ch
        old["ID" + a] = new["ID" + a] - old["D" + a]
    e = [old["E" + a] for a in AXES]
    for i, a in enumerate(AXES):
        ce = curl(e, i, spacing, True)
        h_old = new["H" + a] - coefficients["H" + a][1] * ce
        old["H" + a] = restore(h_old, 0, i)
        old["ICE" + a] = new["ICE" + a] - ce
        old["IH" + a] = new["IH" + a] - old["H" + a]
    return tuple(old[key] for key in STATE_KEYS)


class _Reversible(torch.autograd.Function):
    """Replay the primal trajectory backwards and differentiate one forward step at a time."""

    @staticmethod
    def forward(ctx, sim, record, *args):
        currents = args[3:]
        steps = len(currents[0])
        state = sim._state
        indices = (_pml_indices(sim._sig_h), _pml_indices(sim._sig_d)) if record else ()
        traces = tuple(state[0].new_empty((steps - 1, 3, ix.numel())) for ix in indices)
        for t in range(steps):
            source = tuple(j[t] for j in currents)
            state = fdtd._step(state, source, sim._coeffs, sim.dL)
            if record and t < steps - 1:
                # E follows from D. All four integral fields can be undone by
                # subtraction once H and D have been recovered.
                for k, index in enumerate(indices):
                    if index.numel():
                        for i in range(3):
                            field = state[3 + 3 * k + i]
                            torch.index_select(field.flatten(), 0, index, out=traces[k][t, i])
        if record:
            # No reference to the mutable simulator survives into backward.
            ctx.spacing = sim.dL
            factors = (c for key in PML_KEYS for c in sim._coeffs[key])
            ctx.save_for_backward(*args, *indices, *traces, *state, *factors)
        return state

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, *adjoint):
        saved = iter(ctx.saved_tensors)
        eps = tuple(next(saved).detach().requires_grad_() for _ in AXES)
        currents = tuple(next(saved) for _ in AXES)
        indices = next(saved), next(saved)
        traces = next(saved), next(saved)
        state = tuple(next(saved) for _ in STATE_KEYS)
        coefficients = {key: tuple(next(saved) for _ in range(4)) for key in PML_KEYS}
        coefficients["eps"] = eps
        grad_eps = tuple(torch.zeros_like(x) for x in eps)
        grad_j = tuple(torch.empty_like(j) if j.requires_grad else None for j in currents)

        for t in reversed(range(len(currents[0]))):
            source = tuple(j[t].detach().requires_grad_() for j in currents)
            state = _previous_state(state, source, coefficients, ctx.spacing, indices, traces, t)
            # Time reversal supplies the primal values only. The adjoint is
            # the VJP of the original step, including all lossy PML terms.
            with torch.enable_grad():
                for field in state:
                    field.requires_grad_()
                outputs = fdtd._step(state, source, coefficients, ctx.spacing)
                grads = torch.autograd.grad(outputs, (*state, *eps, *source), adjoint)
                del outputs
            adjoint = grads[:-6]
            for total, delta in zip(grad_eps, grads[-6:-3]):
                total.add_(delta)
            for history, delta in zip(grad_j, grads[-3:]):
                if history is not None:
                    history[t].copy_(delta)
        return None, None, *grad_eps, *grad_j
