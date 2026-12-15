# ceviche

**English** | [简体中文](README.zh-CN.md)

Electromagnetic Simulation Tools + Automatic Differentiation.  Code for paper [Forward-Mode Differentiation of Maxwell's Equations](https://arxiv.org/abs/1908.10507).

![ceviche](img/horizontal-color.png)

## What is ceviche?

`ceviche` provides two core electromagnetic simulation tools for solving Maxwell's equations:

- finite-difference frequency-domain (FDFD)

- finite-difference time-domain (FDTD)

Both use PyTorch tensors and support forward-mode and reverse-mode automatic differentiation. FDFD defaults to PARDISO (double precision) or SciPy (single precision) on CPU and Torch GMRES on CUDA. Single-frequency FDFD also offers two tiled direct solvers. FDTD runs entirely in Torch on the selected device.

This allows you to write code to solve your E&M problem, and then use automatic differentiation on your results.

As a result, you can do gradient-based optimization, sensitivity analysis, or plug your E&M solver into a machine learning model without having to go through the tedious process of deriving your derivatives by hand.

## Examples

The original NumPy/Autograd tutorial is available at [this link](https://github.com/fancompute/workshop-invdesign) with several historical notebook examples (their objectives need conversion to Torch for this version):
1. [Running FDFD simulations in ceviche.](https://nbviewer.jupyter.org/github/fancompute/workshop-invdesign/blob/master/01_First_simulation.ipynb)
2. [Performing inverse design of a mode converter.](https://nbviewer.jupyter.org/github/fancompute/workshop-invdesign/blob/master/02_Invdes_intro.ipynb)
3. [Adding fabrication constraints and device parameterizations.](https://nbviewer.jupyter.org/github/fancompute/workshop-invdesign/blob/master/03_Invdes_parameterization.ipynb)
4. [Inverse design of a wavelength-division multiplexer and advanced topics.](https://nbviewer.jupyter.org/github/fancompute/workshop-invdesign/blob/master/04_Invdes_wdm_scheduling.ipynb)

There are also a few examples in the `examples/*` directory.

## Installation

For local development, use Python 3.12 and [uv](https://docs.astral.sh/uv/) from the repository root:

```sh
uv sync --locked
uv run python -c "import ceviche; print(ceviche.__version__)"
uv build
```

Dependencies are declared in `pyproject.toml` and locked in `uv.lock`.
Packages are built with the `uv_build` backend.
The project uses the CERNET PyPI and Python download mirrors configured in `pyproject.toml`.

PyTorch is pinned to the CUDA 12.6 build of 2.14.1 from its official index.
On the tested Windows/Tesla P100 system (driver 539.41), set CUDA lazy loading
before starting Python; eager loading fails during CUDA initialization:

```powershell
$env:CUDA_MODULE_LOADING = "LAZY"
uv run python -c "import torch; print(torch.ones(1, device='cuda'))"
```

Development checks use the locked Ruff and ty dependencies:

```sh
uv run ruff format .
uv run ruff check .
uv run ty check
```

## Simulation and gradients

Initial grids and sources may be NumPy arrays or tensors; fields and Jacobians
are always Torch tensors. Use Torch operations inside differentiable objectives.
NumPy inputs default to double precision; tensors retain their dtype and device.
Set `dtype=torch.float64` explicitly when constructing design tensors.

```python
import math

import torch

from ceviche import fdfd_ez

# Use "cuda" for the P100, after setting CUDA_MODULE_LOADING as shown above.
device = "cpu"
eps = torch.full((16, 12), 2.0, dtype=torch.float64, device=device, requires_grad=True)
source = torch.zeros_like(eps)
source[7, 5] = 1.0
simulation = fdfd_ez(2 * math.pi * 200e12, 80e-9, eps, [3, 3])
hx, hy, ez = simulation.solve(source)
loss = ez.abs().square().mean()
loss.backward()
print(eps.grad.norm().item())
```

`fdfd_hz` returns `(Ex, Ey, Hz)`. Its matrix and recovered electric fields
use the arithmetic mean of the adjacent relative permittivities at each Yee
edge. For cell-centered Hz and material samples, Ex uses the y and y+1
samples and Ey uses x and x+1, matching the forward Hz differences.
Recompute port modes and reference fields saved with the previous backward
averages before comparing inhomogeneous structures.
A zero or nonfinite edge mean raises `ValueError` during assembly.
Finite nonzero means, including complex values, are used directly.
In FDFD a real precision override such as `dtype=torch.float32` keeps
complex permittivity complex at the requested precision, including loss.

On a one-cell axis with Bloch phase `φ`, the forward difference is
`(exp(iφ) - 1) / dL` and the backward difference is `(1 - exp(-iφ)) / dL`.
Both vanish for a periodic axis (`φ = 0`).

`fdfd_mf_ez` uses source and field shapes
`(2*Nsb+1, Nx, Ny)` and modulation arrays `(harmonics, Nx, Ny)`.
Each sideband uses its own frequency for both PML stretching and
magnetic field recovery. With zero modulation each band reproduces a
single-frequency solve driven by the corresponding source slice.

FDFD evaluates each PML stretch at the derivative output position. The
primary field is centered at i+1/2 between the outer faces 0 and N. Hz
uses a forward difference at i+1 and Ez a backward difference at i.
The low-level derivative helpers default to `polarization="hz"`. Pass
`polarization="ez"` to reproduce the Ez stencil with PML.

### Comparing raw fields on a Yee lattice

For an FDFD simulation, call `sim.fields_on_yee(sim.solve(source))` to use
the [Meep Yee lattice](https://meep.readthedocs.io/en/latest/Yee_Lattice/)
spatial indices. This also accepts raw `solve_many` or multifrequency output.
For Hz, choose the origin so Hz[i,j] is at (i+1/2,j+1/2). For Ez, place
Ez[i,j] at (i,j). In the table, indices on the right refer to raw arrays.

| Aligned component at [i,j] | Physical position in grid units | Raw component |
|---|---|---|
| Ex | (i+1/2,j) | Ex[i,j-1] |
| Ey | (i,j+1/2) | Ey[i-1,j] |
| Hx | (i,j+1/2) | Hx[i,j+1] |
| Hy | (i+1/2,j) | Hy[i+1,j] |

Wraps include the Bloch phase. FDTD already uses these spatial indices.
Alignment preserves the primary field and does not change the simulation,
the phasor sign or units. These are staggered samples. Interpolate onto
common physical coordinates before combining components or comparing
to cell-centered monitor outputs. For Hz, the material input is sampled
at Hz locations. FDTD takes nodal material. The two averaging procedures
can assign different permittivities at an interface.

PML widths and Bloch phases remain constructor arguments. Grid shape is fixed
for a simulation; assigning `eps_r` preserves the design's computation graph.

`ceviche.sources.b_TFSF(sim, mask, theta, background_index=1.0)` uses the
discrete dispersion relation of the two-dimensional stencil. Keep the
injection contour in the homogeneous lossless background and clear of
PML. Specify its refractive index explicitly outside vacuum. The incident
phase normal is `(sin(theta), -cos(theta))` in the positive exponential.
Use `discrete=False` to reproduce the older continuous phase increment.

`SolverOptions(method="gmres", rtol=1e-10, maxiter=2000, restart=80)` controls
iterative solves. The default selects PARDISO on CPU for `float64`/`complex128`,
SciPy on CPU for `float32`/`complex64`, and GMRES on CUDA; most simulations do
not need an explicit method. CPU PARDISO uses the `py-mkl-pardiso` package and
supports real and complex nonsymmetric systems. Its wrapper computes only in
double precision: single-precision inputs would otherwise be promoted internally.
Use `method="scipy"` to explicitly select the SciPy reference backend, or
`method="pardiso"` to require CPU double precision. All paths retain the input
tensor dtype and support the existing implicit gradients and JVPs. Three iterative methods
are available on both CPU and CUDA:

- `gmres`: the default for general CUDA FDFD systems, with Jacobi preconditioning.
- `bicgstab`: a lower-memory alternative for general systems; it can break down
  on some matrices/right-hand sides. Its implicit reverse and forward derivative
  equations use GMRES to handle sparse/basis right-hand sides more reliably.
- `cg`: only for Hermitian positive-definite matrices, not general FDFD systems.

CPU CG/BiCGSTAB use SciPy; their CUDA implementations stay in Torch and use
Jacobi preconditioning. `solve_linear(A, b, iterative_method="bicgstab")` is also
supported. Every solve checks the true residual; failure raises an error.
`maxiter` limits iterations and `restart` controls the GMRES basis size.
CUDA iterations stay on the GPU. Sparse FDFD solves support first-order reverse
gradients and JVPs. Higher derivatives and `vmap` are unsupported. Single
precision may need looser tolerances.

### Tiled direct solves

For the standard single-frequency `fdfd_hz` and `fdfd_ez` stencils, use
`solve_many` to solve several input ports at once. Each returned field has
the same shape as the source batch, `(num_sources, Nx, Ny)`.

```python
from ceviche import SolverOptions, fdfd_hz

options = SolverOptions(method="streamed", rtol=1e-9)
sim = fdfd_hz(omega, dL, eps_r, npml, device="cuda", solver_options=options)
ex, ey, hz = sim.solve_many(sources)
```

- `tiled` retains the local factors for back substitution. Each axis needs at least 5 cells.
- `streamed` recomputes local factors for 16 regions and saves coarse separator
  data in the system temporary directory during the solve. Each axis needs at
  least 20 cells. For a shared process, leave `memory_fraction` unset. Setting
  it temporarily caps the process-wide CUDA allocator on the selected device.

Both methods share elimination across sources, preserve PML and Bloch phases,
and check the residual for each source. Use `float64` or `complex128` materials.
CSR assembly, indexing and residual checks use host memory. The selected Torch
device runs dense block solves and field recovery. CUDA therefore involves
host transfers. These methods skip full-grid COO derivative matrices and their
`Dxf`, `Dxb`, `Dyf` and `Dyb` attributes. They work with `solve` for one source,
support implicit first derivatives, and require explicit selection. Other
single-frequency methods implement `solve_many` by looping over sources.

For repeated solves set `cache_assembly=True` in the grid solver options.
Reassign `sim.eps_r` for each design. The cache compares the full material
with its last snapshot and refreshes changed Ez diagonals or affected Hz
rows, including periodic neighbors. Inspect `sim.grid_stats["rows_updated"]`
after a solve. Allow extra storage and use separate instances for concurrent runs.

`method="resident"` keeps the five-point coefficients, sources, elimination,
recovery and residual checks on the selected device. It builds symbolic indices
on the host once and always caches assembly. Scalar checks can synchronize
CUDA. Budget space for whole batches of fronts. Use `streamed` if they do not fit.
The same precision, shape and derivative rules as `tiled` apply.

With `method="resident", share_factors=True`, forward and adjoint solves share
the same LU factors and interface maps. The adjoint uses conjugate-transposed
triangular solves. Changing the operator invalidates the snapshot. Enable
`reuse_fixed` as well to retain Schur complements for partial updates.

Set `reuse_fixed=True` with `method="resident"` to retain per-front LU factors,
interface maps and Schur complements. Each solve compares operator rows with
the preceding snapshot and invalidates incident fronts and their ancestors.
Changing only the sources reuses the entire factorization. Forward and adjoint
snapshots are independent unless shared. Inspect `blocks_factored` and `blocks_reused` in
`sim.grid_stats`. This option increases persistent memory and benefits local edits.

### Projected responses by augmented partial factorization

With `method="resident"`, `sim.project(sources, probes, direct=D)` returns
`C A⁻¹ B − D` in output-by-input order. Omit `direct` for zero D. Sources and
probes are nonempty batches shaped `(count, Nx, Ny)`. B includes the usual
`1j * omega` source factor. Each probe is a linear row of C on Hz or Ez.
Supply any conjugation, mode weights and normalization in the row itself.
D must match the output shape. Select rows and sources to request a submatrix.

The [APF method](https://arxiv.org/abs/2205.07887) eliminates the grid from the
augmented system. The forward pass skips field recovery and checks local RHS
residuals and finite outputs. Use `solve_many` to check full-field residuals.
By default first-order gradients and JVPs recompute fields through the implicit solver.
`reuse_fixed=True` also works when only sources or probes change.

With `share_factors=True`, pass `gradient="local", design_mask=mask` to
`project` to recover only subtrees covering the material support and its stencil.
The optional boolean grid freezes material derivatives outside the mask for all
modes, including JVPs. It does not clip the field or change the forward solve.
Trainable sources or probes and JVPs use the full implicit path. Check
`grid_stats["gradient"]` after backward for the actual path.

`gradient="augmented", group_size=32` uses the [grouped APF derivative](https://doi.org/10.1021/acsphotonics.3c00911)
with separate left/right weights for non-symmetric stencils. Each group
computes `[C; V] A^-1 [B, U]` for at most `group_size` rank-one terms and
contracts the two cross blocks with the output cotangent. This mode requires
`share_factors=True`. Restrict the active material with `design_mask` for
sparse designs. Large masks may require many passes.

`gradient="rectangular"` shares this traversal but only multiplies and stores
`C A^-1 U` and `V A^-1 B`. It skips both the repeated primal block and the
quadratic self block. Check `groups`, `augmentation_rank` and `self_entries`
in `grid_stats`. Smaller output products need not reduce elapsed time.

`gradient="schur"` saves condensed source and observation blocks. Its
first-order reverse sweep propagates a factored cotangent through separator
merges and samples only the original five-point entries before discarding each
level. `gradient="schur_replay"` recomputes the loads once with observations
compressed by the upstream gradient. Both require `share_factors=True` and
avoid full-grid field arrays for material-only gradients. They still visit
every front and retain numerical factors. The design mask restricts the
returned derivative, not the tree traversal.

For forward-only NumPy workflows, `ceviche.tiled` exposes `assemble_strips`,
`tiled_solve` and `streamed_solve`. The last two accept a canonical complex128
CSR matrix with the five periodic stencil entries per row in x-major order,
complex128 right-hand sides of shape `(Nx * Ny, num_sources)`, and `(Nx, Ny)`.
The caller checks the residual when using these low-level functions.

`jacobian(fun, mode="reverse" | "forward" | "numerical")` returns a matrix
with flattened outputs as rows and inputs as columns. Complex coordinates are
represented as interleaved real/imaginary components, so each complex element
occupies two real coordinates. For scalar losses, prefer `torch.autograd.grad`
or `loss.backward()` to forming a full Jacobian.

`fdtd(eps, dL, [px, py, pz])` supports real positive permittivity and real
current sources. `forward(Jz=source)` advances one step and returns a field
dictionary. `run({"Jz": sources}, checkpoint_steps=32)` accepts a source history
shaped `(steps, Nx, Ny, Nz)` and returns final fields. Checkpointing recomputes
complete state segments during reverse differentiation to reduce stored
activations; use `checkpoint_steps=0` for forward-mode JVPs. `run` resets by
default; `reset=False` continues the current state. `initialize_fields()` or
assigning `eps_r` starts a new trajectory. Do not mutate source tensors before
backward. Multiple backward calls through the same trajectory follow normal
PyTorch graph-lifetime rules.

FDTD takes nodal permittivity samples. For component i, E and D use
the arithmetic mean on the edge from node j to j+1 along axis i.
H is offset by half a cell along the other two axes. Account for these
offsets when comparing fields or reflecting a source. Earlier versions
averaged the preceding edge, which can change results at interfaces.
Uniform media and the 2D Ez sector with a singleton z axis are unaffected
by the material change.

The dimensionless Courant number is fixed for a trajectory. The default
is `0.5/sqrt(3)`, with `dt = courant * dL / C_0`. For d non-singleton
axes, the conservative CFL check requires `d * courant**2 < min(eps_r)`
on construction and material replacement. Set a smaller `courant=` for
low-index media. Keep it fixed when comparing designs or differentiating.
The solver stores E, vacuum-impedance-scaled H, and D divided by vacuum
permittivity. Each J argument directly adds a displacement increment
to that normalized D. For an SI impressed electric current density in
the interior, pass `-dt * J_SI / EPSILON_0` at the half time step.
With the `exp(+i omega t)` convention and the existing `+i omega` right-hand
side, the matching `fdfd_ez` source is `-J_SI`. When comparing the discrete
solvers directly, use `omega = 2*sin(theta/2)/dt` for a time phase advance
theta. FDTD returns E at step n+1 and H at n+1/2. For 1D Ez propagation
along x, FDTD Hy[i] corresponds to FDFD Hy[i+1].

For first-order reverse differentiation of long runs, enable reversible replay.
Set `requires_grad=True` on the permittivity and/or source history before use.

```python
sim = fdtd(eps, dL, [px, py, pz])
fields = sim.run({"Jz": sources}, reversible=True)
fields["Ez"].square().sum().backward()
```

PML thickness counts cells inward from each outer face. Conductivities are
sampled separately at each staggered H and D location on all three axes.
The uniaxial PML uses trapezoidal time integration for both the field
and the curl histories. Keep physical sources and probes outside the layers.
The forward pass keeps the final state and the affected samples of each
H and D component in the PML, including edges and corners.
Backward reconstructs the interior in reverse time and differentiates each
original forward step, including the PML. This trades computation for memory.
For T steps, N grid cells and B cells affected by the PML, the stored field
history takes O(N + T B) space. Dense source arrays and their requested
gradients still take O(T N) space. Check accuracy against a short ordinary
run when using single precision or very long trajectories.

Reversible runs require `reset=True` and `checkpoint_steps=0`. Use the
default unrolled mode for JVPs or higher derivatives.

`adam_optimize` uses native Torch Adam; `jac=None` computes a gradient from
the objective, a callable supplies a gradient, and `jac=True` means the objective
returns `(loss, gradient)`. Bounds project each update; callbacks receive
`(iteration, loss_history, detached_parameters)` before the update.

`modes.get_modes` and `modes.insert_mode` are explicitly nondifferentiable CPU
preprocessing via SciPy, including when the surrounding simulation uses CUDA.
They return tensors on the input device and require detached permittivity.

`get_modes(eps_cross, omega, dL, npml)` returns `(eps_eff, profiles)` by
default. Each column of `profiles` is a unit-norm mode. Its eigenvalue is
`eps_eff = (beta / k0)**2`, with `k0 = omega / C_0`. Use it directly as
the relative permittivity in an effective-index model (EIM).

```python
from ceviche.modes import get_modes

eps_eff, profiles = get_modes(eps_cross, omega, dL, npml=0)
eps_region = eps_eff[0]
```

For effective indices `n_eff = beta / k0`, pass `return_neff=True`.
`insert_mode` returns the source grid with the selected profile.

`viz.real`, `viz.abs`, and `utils.imarr` detach tensors and transfer them to CPU
for plotting. Use `tensor.to_numpy` explicitly at other external boundaries.

## Examples and tests

The scripts and four notebooks under `examples/` use the Torch API. Density
filters live in `ceviche.filters`; no scikit-image or Angler installation is
required. Run notebooks with `examples/` as the working directory so their
included data paths resolve. To run a Python example interactively, install
`ipykernel` in the project environment (`uv pip install ipykernel`), open the
`.py` file in VS Code with the Jupyter extension, select the project kernel,
and click **Run Cell** on each `# %%` section from top to bottom. You can
also run the file directly with Python. For a quick run, reduce the number
of optimization iterations or the simulated duration in the parameter cell.

```sh
uv run ruff format --check .
uv run ruff check .
uv run ty check
uv run python -m compileall -q ceviche tests examples
uv run python -m unittest discover -s tests -v
uv build
```

Tests cover complex sparse derivatives, real/complex material and source
gradients, PML/Bloch conditions, multifrequency coupling, an analytic discrete
plane wave, FDTD checkpointing, optimizers, filters, modes, and FFTs. CUDA
comparisons run when CUDA is available; set the documented environment variable
before running on the tested Windows/P100 system. Temporary migration probes
and reference data are not part of the repository.

### Electromagnetic benchmarks

The CPU benchmarks use a 1.55 µm vacuum wavelength. Each assertion names the
field, solver, or physical quantity being checked.

| Benchmark | Reference and acceptance criterion |
| --- | --- |
| FDTD plane pulse in a uniform dielectric | The delay between two probes agrees with `n Δx / c` within 2%, and the waveform L2 norms agree within 1%. |
| PML at normal incidence | FDFD fits incident and reflected waves on each side of a current sheet. Reflected power and outer-edge intensity must each be below one millionth of the incident value. FDTD residual pulse energy must fall below one millionth of the periodic control. |
| Straight dielectric slab | A 0.48 µm core with index 2 in air is compared with the even TE slab dispersion relation. The projected FDFD field gives the longitudinal propagation constant. On 80, 40 and 20 nm grids, each halving must reduce its error to at most 35% of the previous error, with final relative error below 0.3%. [Slab dispersion relation](https://utw10817.utweb.utexas.edu/2012/AmirSPIEPW2011.pdf) |
| Power balance and absorption | Incident flux equals outgoing flux plus integrated dielectric loss within a relative tolerance of `1e-8`. For indices 1.5 and 1.5 − 0.04i, power transmission must agree with Beer–Lambert attenuation within 0.005 in absolute power fraction. |
| FDFD precision and backends | Three analytic discrete Fourier modes on a 64 × 48 periodic grid provide the same reference field for all solvers. Relative L2 error limits are `2e-5` for single-precision SciPy, `1e-10` for double-precision SciPy and PARDISO, and `4e-5` for single-precision GMRES. Optional CUDA GMRES also runs in double precision with a `1e-9` limit. |

Run the CPU benchmarks independently:

```sh
uv run python -m unittest discover -s tests -p test_em_benchmarks.py -k TestCPUPhysics -v
```

Run the optional CUDA benchmarks on the P100 from PowerShell:

```powershell
$env:CUDA_MODULE_LOADING = "LAZY"
$env:CEVICHE_TEST_CUDA = "1"
uv run python -m unittest discover -s tests -p test_em_benchmarks.py -k TestCUDAPhysics -v
```

## Credits

If you use this for your research or work, please cite

    @article{hughes2019forward,
      title={Forward-Mode Differentiation of Maxwell’s Equations},
      author={Hughes, Tyler W and Williamson, Ian AD and Minkov, Momchil and Fan, Shanhui},
      journal={ACS Photonics},
      volume={6},
      number={11},
      pages={3010--3016},
      year={2019},
      publisher={ACS Publications}
    }

Our logo was created by [@nagilmer](http://nadinegilmer.com/)
