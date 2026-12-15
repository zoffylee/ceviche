"""Augmented partial factorization versus independent full-field projections."""

import unittest
from unittest.mock import patch

import torch

from ceviche import SolverOptions, fdfd_ez, fdfd_hz


def simulation(cls, eps, method="resident", **options):
    return cls(
        1.22e15,
        71e-9,
        eps,
        [2, 1],
        (0.34, -0.2),
        solver_options=SolverOptions(method=method, **options),
    )


class TestProjection(unittest.TestCase):
    def setUp(self):
        gen = torch.Generator().manual_seed(341)
        self.eps = torch.rand((27, 31), dtype=torch.float64, generator=gen) + 1.9
        self.j = torch.randn((3, 27, 31), dtype=torch.complex128, generator=gen)
        self.c = torch.randn((2, 27, 31), dtype=torch.complex128, generator=gen)
        self.d = torch.randn((2, 3), dtype=torch.complex128, generator=gen)

    def test_no_volume_recovery_and_reuse(self):
        sim = simulation(fdfd_hz, self.eps, reuse_fixed=True)
        c = torch.zeros_like(self.c)
        c[0, 0, 0] = 1
        c[1, -1, :] = self.c[1, -1, :]
        for probes in (self.c, c, c[1:]):
            with patch("ceviche._resident.ResidentSystem.recover", side_effect=AssertionError):
                actual = sim.project(self.j, probes)
            self.assertEqual(sim.grid_stats["recovered_fields"], 0)
            target = sim.solve_many(self.j)[2]
            self.assertEqual(sim.grid_stats["blocks_factored"], 0)
            self.assertEqual(sim.grid_stats["recovered_fields"], 3)
            expected = probes.flatten(1) @ target.flatten(1).T
            torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-11)

    def test_fields_derivatives_and_direct_term(self):
        for cls, material in ((fdfd_ez, self.eps), (fdfd_hz, self.eps + 0.01j)):

            def evaluate(device, method, cls=cls, material=material):
                args = tuple(
                    x.detach().to(device).requires_grad_()
                    for x in (material, self.j, self.c, self.d)
                )

                def run(e, j, c, d):
                    sim = simulation(cls, e, method)
                    if method == "resident":
                        return sim.project(j, c, direct=d)
                    return c.flatten(1) @ sim.solve_many(j)[2].flatten(1).T - d

                value = run(*args)
                grads = torch.autograd.grad(value.abs().square().mean(), args)
                tangent = torch.func.jvp(run, args, tuple(torch.ones_like(x) for x in args))[1]
                return [x.detach().cpu() for x in (value, *grads, tangent)]

            ref = evaluate("cpu", "scipy")
            for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
                with self.subTest(cls=cls, device=device):
                    result = evaluate(device, "resident")
                    for actual, expected in zip(result, ref, strict=True):
                        self.assertLess(((actual - expected).norm() / expected.norm()).item(), 1e-9)

    def test_functional_reverse_and_numerical_derivative(self):
        def objective(e):
            sim = simulation(fdfd_hz, e, reuse_fixed=True)
            return sim.project(self.j, self.c).abs().square().sum()

        grad = torch.func.grad(objective)(self.eps)
        direction = self.j[0].real
        h = 1e-5
        numerical = (objective(self.eps + h * direction) - objective(self.eps - h * direction)) / (
            2 * h
        )
        torch.testing.assert_close((grad * direction).sum(), numerical, rtol=1e-6, atol=1e-12)

    def test_only_one_differentiable_input(self):
        for source_grad in (False, True):
            sim = simulation(fdfd_hz, self.eps)
            j = self.j.detach().requires_grad_(source_grad)
            c = self.c.detach().requires_grad_(not source_grad)
            variable = j if source_grad else c
            value = sim.project(j, c)
            actual = torch.autograd.grad(value.abs().square().mean(), variable)[0]
            full = c.flatten(1) @ sim.solve_many(j)[2].flatten(1).T
            expected = torch.autograd.grad(full.abs().square().mean(), variable)[0]
            torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-11)

    def test_shared_projected_and_adjoint_solves(self):
        eps = self.eps.requires_grad_()
        sim = simulation(fdfd_hz, eps, share_factors=True)
        value = sim.project(self.j, self.c)
        torch.testing.assert_close(sim.project(2 * self.j, self.c), 2 * value)
        with patch("ceviche._resident.Factors.build", side_effect=AssertionError):
            actual = torch.autograd.grad(value.abs().sum(), eps)[0]
        ref = simulation(fdfd_hz, eps, "scipy")
        target = self.c.flatten(1) @ ref.solve_many(self.j)[2].flatten(1).T
        expected = torch.autograd.grad(target.abs().sum(), eps)[0]
        torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-12)

    def test_validation(self):
        sim = simulation(fdfd_ez, self.eps)
        with self.assertRaisesRegex(ValueError, "resident"):
            simulation(fdfd_ez, self.eps, "tiled").project(self.j, self.c)
        for j, c, d in (
            (self.j[:0], self.c, None),
            (self.j, self.c[0], None),
            (self.j, self.c * float("nan"), None),
            (self.j, self.c, self.d.T),
        ):
            with self.assertRaises(ValueError):
                sim.project(j, c, direct=d)
        with self.assertRaisesRegex(RuntimeError, "residual"):
            simulation(fdfd_ez, self.eps, rtol=1e-24).project(self.j, self.c)
