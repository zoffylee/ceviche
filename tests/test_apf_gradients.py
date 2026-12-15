"""Projected material derivatives on lossy, non-symmetric periodic grids."""

import unittest
from unittest.mock import patch

import torch

from ceviche import SolverOptions, fdfd_ez, fdfd_hz


def simulation(cls, e, **options):
    return cls(
        1.24e15,
        61e-9,
        e,
        [2, 3],
        (0.31, -0.27),
        solver_options=SolverOptions(method="resident", share_factors=True, **options),
    )


class TestPullback(unittest.TestCase):
    def setUp(self):
        gen = torch.Generator().manual_seed(4)
        self.e = 2 + torch.rand((24, 31), dtype=torch.float64, generator=gen)
        self.j = torch.randn((3, *self.e.shape), dtype=torch.complex128, generator=gen)
        self.c = torch.randn((4, *self.e.shape), dtype=torch.complex128, generator=gen)
        self.mask = torch.zeros_like(self.e, dtype=torch.bool)
        self.mask[-2:, -2:] = True
        self.mask[7:9, 13] = True

    def check_method(self, method, **kwargs):
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for cls, eps in ((fdfd_ez, self.e), (fdfd_hz, self.e + 0.02j)):
                e = eps.to(device).requires_grad_()
                sim = simulation(cls, e)
                j, c = self.j.to(device), self.c.to(device)
                mask = self.mask.to(device)
                base = c.flatten(1) @ sim.solve_many(j)[2].flatten(1).T
                expected = torch.autograd.grad(base.abs().square().sum(), e)[0]
                value = sim.project(j, c, design_mask=mask, gradient=method, **kwargs)
                torch.testing.assert_close(value, base, rtol=1e-9, atol=1e-12)
                with (
                    patch("ceviche._resident.ResidentSystem.recover", side_effect=AssertionError),
                    patch("ceviche._resident.Factors.build", side_effect=AssertionError),
                ):
                    actual = torch.autograd.grad(value.abs().square().sum(), e)[0]
                self.assertEqual(sim.grid_stats["gradient"], method)
                self.assertEqual(sim.grid_stats["recovered_fields"], 0)
                self.assertEqual(actual[~mask].count_nonzero(), 0)
                error = (actual[mask] - expected[mask]).norm() / expected[mask].norm()
                self.assertLess(error.item(), 1e-8)
        return sim.grid_stats

    def test_local(self):
        stats = self.check_method("local")
        self.assertLess(stats["recovered_cells"], self.e.numel())

    def check_functional(self, method, **kwargs):
        def objective(e):
            return (
                simulation(fdfd_hz, e)
                .project(self.j, self.c, design_mask=self.mask, gradient=method, **kwargs)
                .abs()
                .sum()
            )

        tangent = self.j[0].real
        actual = torch.func.grad(objective)(self.e)
        jvp = torch.func.jvp(objective, (self.e,), (tangent,))[1]
        h = 1e-5
        delta = h * self.mask * tangent
        numerical = (objective(self.e + delta) - objective(self.e - delta)) / (2 * h)
        for val in ((tangent * actual).sum(), jvp):
            torch.testing.assert_close(val, numerical, rtol=2e-6, atol=1e-12)

    def test_local_transforms(self):
        self.check_functional("local")

    def test_grouped_augmentation(self):
        for width in (4, 64):
            stats = self.check_method("augmented", group_size=width)
            rank = stats["augmentation_rank"]
            self.assertEqual(stats["groups"], (rank + width - 1) // width)
            self.assertEqual(
                stats["self_entries"], (rank // width) * width**2 + (rank % width) ** 2
            )
        self.check_functional("augmented", group_size=5)
        with self.assertRaisesRegex(ValueError, "group_size"):
            simulation(fdfd_hz, self.e).project(self.j, self.c, gradient="augmented", group_size=0)

    def test_rectangular_skips_self_block(self):
        stats = self.check_method("rectangular", group_size=7)
        self.assertEqual(stats["self_entries"], 0)
        self.assertGreater(stats["groups"], 1)
        self.check_functional("rectangular", group_size=7)
        sim = simulation(fdfd_hz, self.e.requires_grad_())
        kwargs = {"design_mask": self.mask, "group_size": 4}
        grads = []
        for method in ("augmented", "rectangular"):
            value = sim.project(self.j, self.c, gradient=method, **kwargs)
            grads.append(torch.autograd.grad(value.real.sum(), self.e)[0])
        torch.testing.assert_close(*grads, rtol=1e-10, atol=1e-13)

    def test_schur_vjp(self):
        for method in ("schur", "schur_replay"):
            stats = self.check_method(method)
            self.assertEqual(
                stats["replayed_levels"], stats["schur_levels"] if method == "schur_replay" else 0
            )
            self.check_functional(method)

    def test_schur_interleaved_saved_loads(self):
        e = (self.e + 0.01j).requires_grad_()
        sim = simulation(fdfd_hz, e, reuse_fixed=True)
        a = sim.project(self.j, self.c, gradient="schur")
        sim.eps_r = e + 0.3
        b = sim.project(self.j * 1j, self.c[:2], gradient="schur_replay")
        actual = torch.autograd.grad(a.abs().sum() + b.imag.sum(), e)[0]
        f = simulation(fdfd_hz, e).project(self.j, self.c)
        h = simulation(fdfd_hz, e + 0.3).project(self.j * 1j, self.c[:2])
        expected = torch.autograd.grad(f.abs().sum() + h.imag.sum(), e)[0]
        self.assertLess(((actual - expected).norm() / expected.norm()).item(), 1e-8)

    def test_interleaved_and_empty(self):
        e = self.e.requires_grad_()
        sim = simulation(fdfd_hz, e, reuse_fixed=True)
        for mask in (torch.zeros_like(self.mask), self.mask, None):
            sim.eps_r = e
            actual = sim.project(self.j, self.c, design_mask=mask, gradient="local")
            expected = sim.project(self.j, self.c, design_mask=mask)
            sim.eps_r = e.detach() + 0.01
            sim.solve(self.j[0])
            grads = [torch.autograd.grad(v.abs().sum(), e)[0] for v in (actual, expected)]
            torch.testing.assert_close(*grads, rtol=1e-9, atol=1e-12)

    def test_mask_and_fallback(self):
        sim = simulation(fdfd_ez, self.e.requires_grad_())
        for invalid in (self.mask[0], self.e):
            with self.assertRaisesRegex(ValueError, "design_mask"):
                sim.project(self.j, self.c, design_mask=invalid)
        with self.assertRaisesRegex(ValueError, "gradient"):
            sim.project(self.j, self.c, gradient="unknown")
        y = sim.project(self.j.requires_grad_(), self.c, design_mask=self.mask, gradient="local")
        ge, gj = torch.autograd.grad(y.abs().sum(), (self.e, self.j))
        self.assertEqual(sim.grid_stats["gradient"], "implicit")
        self.assertEqual(ge[~self.mask].count_nonzero(), 0)
        self.assertGreater(gj.norm(), 0)
