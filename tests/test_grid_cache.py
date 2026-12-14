"""Repeated solves on synthetic grids with PML and nonzero Bloch phases."""

import unittest

import torch

from ceviche import SolverOptions, fdfd_ez, fdfd_hz


def make_sim(cls, eps, method, **kwargs):
    return cls(
        1.1e15,
        63e-9,
        eps,
        (2, 3),
        (0.31, -0.17),
        solver_options=SolverOptions(method=method, **kwargs),
    )


class TestAssembly(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(22)
        self.eps = 2 + torch.rand((23, 27), dtype=torch.float64, generator=g)
        self.sources = torch.randn((2, 23, 27), dtype=torch.complex128, generator=g)

    def test_local_changes_wraparound_and_cache_hits(self):
        for cls in (fdfd_hz, fdfd_ez):
            for method in ("tiled", "streamed"):
                eps = self.eps + 0.01j
                sim = make_sim(cls, eps, method, cache_assembly=True)
                with torch.inference_mode():
                    sim.solve_many(self.sources)
                self.assertEqual(sim.grid_stats["rows_updated"], eps.numel())
                sim.solve(self.sources[0])
                self.assertEqual(sim.grid_stats["rows_updated"], 0)
                eps[-1, -1] += 0.2
                actual = sim.solve_many(self.sources)
                self.assertEqual(sim.grid_stats["rows_updated"], 5 if cls is fdfd_hz else 1)
                target = make_sim(cls, eps, "scipy").solve_many(self.sources)
                torch.testing.assert_close(actual, target, rtol=1e-9, atol=1e-12)

    def test_cached_implicit_derivatives_and_invalid_update(self):
        sim = make_sim(fdfd_hz, self.eps, "tiled", cache_assembly=True)
        sim.eps_r = self.eps * 0
        with self.assertRaisesRegex(ValueError, "edge-averaged"):
            sim.solve(self.sources[0])
        e = self.eps.requires_grad_()
        sim.eps_r = e
        x = sim.solve_many(self.sources)[2]
        # Interleave a different material before backpropagating.
        sim.eps_r = e.detach() + 0.1
        sim.solve(self.sources[0])
        ref = make_sim(fdfd_hz, e, "scipy").solve_many(self.sources)[2]

        def grad(z):
            return torch.autograd.grad(z.abs().square().sum(), e)[0]

        torch.testing.assert_close(grad(x), grad(ref), rtol=1e-9, atol=1e-12)
        with self.assertRaisesRegex(ValueError, "cache_assembly"):
            SolverOptions(method="scipy", cache_assembly=True)
