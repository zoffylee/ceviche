"""Hybrid direct FDFD backends against the independent COO/SciPy path."""

import unittest
from unittest.mock import patch

import numpy as np
import torch

from ceviche import SolverOptions, fdfd_ez, fdfd_hz, fdfd_mf_ez
from ceviche.solvers import sparse_solve
from ceviche.tiled import assemble_strips, tiled_solve


def inputs(shape):
    generator = torch.Generator().manual_seed(31)
    eps = 2 + torch.rand(shape, dtype=torch.float64, generator=generator)
    sources = torch.randn((3, *shape), dtype=torch.complex128, generator=generator)
    return eps, sources


def simulation(cls, eps, method, **kwargs):
    return cls(
        1.26e15,
        70e-9,
        eps,
        [2, 3],
        bloch_phases=[0.23, -0.17],
        solver_options=SolverOptions(method=method, **kwargs),
    )


class TestTiled(unittest.TestCase):
    def check_derivatives(self, device):
        eps, sources = inputs((33, 29))
        for cls, material in ((fdfd_hz, eps + 0.02j), (fdfd_ez, eps)):

            def evaluate(method, target, cls=cls, material=material):
                u = material.to(target).requires_grad_()
                b = sources.to(target).requires_grad_()

                def solve(e, s):
                    return simulation(cls, e, method).solve_many(s)

                fields = solve(u, b)
                loss = sum(z.abs().square().mean() for z in fields)
                grads = torch.autograd.grad(loss, (u, b))
                tangent = torch.func.jvp(solve, (u, b), (torch.ones_like(u), b * 1j))[1]
                return tuple(z.detach().cpu() for z in (*fields, *grads, *tangent))

            reference = evaluate("scipy", "cpu")
            for method in ("tiled", "streamed", "resident"):
                with self.subTest(method=method, polarization=cls.__name__, device=device):
                    result = evaluate(method, device)
                    for actual, expected in zip(result, reference, strict=True):
                        relative = (actual - expected).norm() / expected.norm()
                        self.assertLess(relative.item(), 1e-10)

    def test_cpu_fields_gradients_and_jvp(self):
        self.check_derivatives("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_fields_gradients_and_jvp(self):
        self.check_derivatives("cuda")
        before = torch.cuda.memory.get_per_process_memory_fraction()
        eps, sources = inputs((20, 20))
        simulation(fdfd_hz, eps.cuda(), "streamed", memory_fraction=0.94).solve(sources[0])
        self.assertEqual(torch.cuda.memory.get_per_process_memory_fraction(), before)

    def test_single_source_and_padded_regions(self):
        for shape in ((5, 7), (24, 24), (21, 49), (53, 21)):
            eps, sources = inputs(shape)
            ref = simulation(fdfd_hz, eps, "scipy").solve(sources[0])
            for method in (
                ("tiled", "resident") if min(shape) < 20 else ("tiled", "streamed", "resident")
            ):
                with self.subTest(method=method, shape=shape):
                    fields = simulation(fdfd_hz, eps, method).solve(sources[0])
                    torch.testing.assert_close(fields, ref, rtol=1e-9, atol=1e-12)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_resident_reuses_layout_without_host_fields(self):
        eps, sources = inputs((28, 31))
        sim = simulation(fdfd_hz, eps.cuda(), "resident")
        currents = sources.cuda().requires_grad_()
        sim.solve_many(currents)
        with (
            patch("ceviche._grid_solve.to_numpy", side_effect=AssertionError),
            patch("ceviche._resident._fronts", side_effect=AssertionError),
            patch.object(torch.Tensor, "cpu", side_effect=AssertionError),
        ):
            sim.eps_r[1, 2] += 0.1
            z = sim.solve_many(currents)[2]
            self.assertEqual(sim.grid_stats["rows_updated"], 5)
            grad = torch.autograd.grad(z.abs().square().sum(), currents)[0]
            self.assertTrue(z.is_cuda and grad.is_cuda)
            self.assertEqual(sim.grid_stats["rows_updated"], 0)

    def test_directional_derivative_of_real_material(self):
        eps, sources = inputs((21, 23))
        direction = sources[1].real
        sim = simulation(fdfd_hz, eps, "streamed")

        def objective(e):
            sim.eps_r = e
            return sim.solve(sources[0])[2].abs().square().mean()

        (grad,) = torch.autograd.grad(objective(eps.requires_grad_()), eps)
        h = 1e-5
        with torch.no_grad():
            finite = (objective(eps + h * direction) - objective(eps - h * direction)) / (2 * h)
        torch.testing.assert_close((grad * direction).sum(), finite, rtol=1e-6, atol=0)

    def test_reject_nonlocal_stencil(self):
        eps, sources = inputs((20, 20))
        a = assemble_strips(eps.numpy(), 1.26e15, 70e-9, 2)
        perm = np.roll(np.arange(a.shape[0]), 1)
        a = a[perm][:, perm]
        a.sort_indices()
        with self.assertRaisesRegex(ValueError, "periodic five-point"):
            tiled_solve(a, sources.numpy().reshape(3, -1).T, eps.shape, device="cpu")

    def test_invalid_inputs_and_residual_limit(self):
        eps, sources = inputs((20, 20))
        with self.assertRaisesRegex(RuntimeError, "residual"):
            simulation(fdfd_hz, eps, "resident", rtol=1e-25).solve_many(sources)
        with self.assertRaisesRegex(ValueError, "float64"):
            simulation(fdfd_ez, eps.float(), "tiled")
        with self.assertRaisesRegex(ValueError, "at least 20"):
            simulation(fdfd_ez, eps[:-1], "streamed")
        with self.assertRaisesRegex(ValueError, "memory_fraction"):
            SolverOptions(method="tiled", memory_fraction=0.75)
        with self.assertRaisesRegex(ValueError, "two-dimensional"):
            sparse_solve(None, None, None, options=SolverOptions(method="tiled"))
        with self.assertRaisesRegex(ValueError, "single-frequency"):
            fdfd_mf_ez(
                1.26e15,
                70e-9,
                eps,
                1e10,
                eps[None],
                eps[None],
                1,
                [2, 3],
                solver_options=SolverOptions(method="streamed"),
            )
        with self.assertRaisesRegex(ValueError, "nonempty batch"):
            simulation(fdfd_hz, eps, "tiled").solve_many(sources[:0])
        with self.assertRaisesRegex(ValueError, "edge-averaged"):
            simulation(fdfd_hz, eps * 0, "tiled").solve(sources[0])
        with self.assertRaisesRegex(RuntimeError, "residual"):
            simulation(fdfd_hz, eps, "tiled", rtol=1e-25).solve_many(sources)
