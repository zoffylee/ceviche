import cmath
import math
import unittest

import torch

from ceviche import fdfd_ez, fdfd_hz
from ceviche.constants import EPSILON_0, MU_0
from ceviche.derivatives import compute_derivative_matrices
from ceviche.solvers import SolverOptions
from ceviche.sources import b_TFSF, compute_f


class TestPlaneWave(unittest.TestCase):
    def test_no_scattered_wave_in_uniform_background(self):
        # An exact incident solution leaves only roundoff outside the contour.
        for index, angle in ((1.0, 0.45), (1.5, -0.73)):
            eps = torch.full((67, 61), index**2, dtype=torch.float64)
            mask = torch.zeros_like(eps)
            mask[18:-18, 18:-18] = 1
            for cls in (fdfd_ez, fdfd_hz):
                for method in ("scipy", "resident"):
                    sim = cls(
                        2 * math.pi * 200e12,
                        80e-9,
                        eps,
                        [12, 12],
                        solver_options=SolverOptions(method=method),
                    )
                    wave = sim.solve(b_TFSF(sim, mask, angle, background_index=index))[2]
                    self.assertLess(wave[mask == 0].abs().max().item(), 1e-10)
                    self.assertLess((wave[mask == 1].abs() - 1).abs().max().item(), 1e-10)

    def test_incident_dispersion_angle_derivative_and_cutoff(self):
        angle = torch.tensor(0.32, dtype=torch.float64, requires_grad=True)

        def objective(a):
            return compute_f(a, 1.55e-6, 90e-9, (9, 8)).real.sum()

        self.assertTrue(torch.autograd.gradcheck(objective, (angle,)))
        with self.assertRaisesRegex(ValueError, "propagating"):
            compute_f(0.0, 1.55e-6, 0.6e-6, (9, 8))
        continuous = compute_f(0.0, 1.55e-6, 90e-9, (9, 8), discrete=False)
        self.assertAlmostEqual(continuous[1].angle().item(), -2 * math.pi * 90 / 1550)

    def test_single_cell_bloch_stencils(self):
        dl = 80e-9
        for phases in ((0.0, 0.0), (0.3, -0.7)):
            matrices = compute_derivative_matrices(1.0, (1, 1), (0, 0), dl, *phases)
            for phase, forward, backward in zip(phases, matrices[::2], matrices[1::2]):
                df = (cmath.exp(1j * phase) - 1) / dl
                db = (1 - cmath.exp(-1j * phase)) / dl
                for matrix, expected in ((forward, df), (backward, db)):
                    actual = matrix.to_dense()
                    torch.testing.assert_close(
                        actual, torch.full_like(actual, expected), rtol=1e-14, atol=0
                    )

    def test_discrete_periodic_plane_wave(self):
        cases = [
            ((16, 12), (0.0, 0.0), 2.0),
            ((8, 1), (0.0, 0.0), 2.0),
            ((1, 8), (0.0, 0.0), 2.0),
            ((8, 1), (0.3, -0.7), 2.0),
            ((1, 8), (0.3, -0.7), 2.0),
            ((1, 1), (0.0, 0.0), 2.0),
            ((1, 1), (0.3, -0.7), 1e-8),
        ]
        for shape, phases, eps in cases:
            with self.subTest(shape=shape, phases=phases, eps=eps):
                self.check_plane_wave(shape, phases, eps)

    def test_yee_alignment_batched_bloch_and_gradients(self):
        eps = torch.full((8, 7), 2.25, dtype=torch.float64)
        rng = torch.Generator().manual_seed(42)
        source = torch.randn((2, 8, 7), dtype=torch.complex128, generator=rng)
        for cls in (fdfd_ez, fdfd_hz):
            sim = cls(
                2 * math.pi * 2e14,
                80e-9,
                eps,
                (1, 2),
                (0.23, -0.35),
                solver_options=SolverOptions(method="resident"),
            )
            raw = sim.solve_many(source)
            aligned = sim.fields_on_yee(raw)
            self.assertIs(aligned[2], raw[2])
            for i, component in enumerate(aligned):
                torch.testing.assert_close(component.norm(), raw[i].norm())
                for b in (0, 1):
                    single = sim.fields_on_yee(tuple(f[b] for f in raw))
                    torch.testing.assert_close(component[b], single[i])
            inputs = tuple(f.detach().requires_grad_() for f in raw)
            loss = sum(x.abs().square().sum() for x in sim.fields_on_yee(inputs))
            for grad, f in zip(torch.autograd.grad(loss, inputs), raw):
                torch.testing.assert_close(grad, 2 * f)
            with self.assertRaises(ValueError):
                sim.fields_on_yee(raw[:2])

    def check_plane_wave(self, shape, phases, eps):
        nx, ny = shape
        dl, omega = 80e-9, 2 * math.pi * 200e12
        px, py = [(phase + (2 * math.pi if n > 1 else 0)) / n for phase, n in zip(phases, shape)]
        x = torch.arange(nx, dtype=torch.float64)[:, None]
        y = torch.arange(ny, dtype=torch.float64)[None, :]
        wave = torch.exp(1j * (px * x + py * y))
        k2 = 4 * (math.sin(px / 2) ** 2 + math.sin(py / 2) ** 2) / dl**2
        for cls in [fdfd_ez, fdfd_hz]:
            sim = cls(omega, dl, torch.full(shape, eps, dtype=torch.float64), [0, 0], phases)
            if cls is fdfd_ez:
                eigenvalue = k2 / MU_0 - EPSILON_0 * omega**2 * eps
                scale = 1j * omega * MU_0 * dl
                fx = -(1 - cmath.exp(-1j * py)) * wave / scale
                fy = (1 - cmath.exp(-1j * px)) * wave / scale
            else:
                eigenvalue = MU_0 * omega**2 - k2 / (EPSILON_0 * eps)
                scale = 1j * omega * EPSILON_0 * eps * dl
                fx = (cmath.exp(1j * py) - 1) * wave / scale
                fy = -(cmath.exp(1j * px) - 1) * wave / scale
            fields = sim.solve(wave * eigenvalue / (1j * omega))
            for actual, expected in zip(fields, (fx, fy, wave)):
                torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-12)
            # Evaluate the discrete curls at the physical Meep sample
            # coordinates, independently of the raw storage convention.
            if cls is fdfd_ez:
                dx = 2j * math.sin(px / 2) * cmath.exp(0.5j * px)
                dy = 2j * math.sin(py / 2) * cmath.exp(0.5j * py)
                expected_yee = (-dy * wave / scale, dx * wave / scale, wave)
            else:
                dx = 2j * math.sin(px / 2) * cmath.exp(-0.5j * px)
                dy = 2j * math.sin(py / 2) * cmath.exp(-0.5j * py)
                expected_yee = (dy * wave / scale, -dx * wave / scale, wave)
            for actual, expected in zip(sim.fields_on_yee(fields), expected_yee):
                torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
