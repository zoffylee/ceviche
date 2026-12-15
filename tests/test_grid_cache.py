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

    def test_reuse_with_new_currents_local_and_global_changes(self):
        with self.assertRaisesRegex(ValueError, "reuse_fixed"):
            SolverOptions(method="streamed", reuse_fixed=True)
        for cls in (fdfd_ez, fdfd_hz):
            eps = self.eps + 0.01j
            sim = make_sim(cls, eps, "resident", reuse_fixed=True)
            for step in range(5):
                if step == 2:
                    eps[6, 9] += 0.5
                if step == 3:
                    eps[-1, -1] += 0.12j
                if step == 4:
                    eps += 0.1
                currents = self.sources[:1] if step == 0 else self.sources * (step + 1j)
                z = sim.solve_many(currents)
                stats = sim.grid_stats
                if step == 1:
                    self.assertEqual(stats["blocks_factored"], 0)
                else:
                    self.assertGreater(stats["blocks_factored"], 0)
                if step in (0, 4):
                    self.assertEqual(stats["blocks_reused"], 0)
                else:
                    self.assertGreater(stats["blocks_reused"], 0)
                ref = make_sim(cls, eps, "scipy").solve_many(currents)
                torch.testing.assert_close(z, ref, rtol=1e-9, atol=1e-11)

    def test_shared_factor_adjoint_and_interleaved_material(self):
        with self.assertRaisesRegex(ValueError, "share_factors"):
            SolverOptions(method="tiled", share_factors=True)
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for fixed in (True, False):
                e = (self.eps + 0.02j).to(device).requires_grad_()
                j = self.sources.to(device).requires_grad_()
                sim = make_sim(fdfd_hz, e, "resident", share_factors=True, reuse_fixed=fixed)
                ref = make_sim(fdfd_hz, e.detach().cpu().requires_grad_(), "scipy")
                currents = j.detach().cpu().requires_grad_()
                loss = ref.solve_many(currents)[2].abs().square().sum()
                expected = torch.autograd.grad(loss, (ref.eps_r, currents))
                for interleave in (False, True):
                    sim.eps_r = e
                    z = sim.solve_many(j)[2]
                    if interleave:
                        sim.eps_r = e.detach() + 0.25
                        sim.solve(j[0])
                    actual = torch.autograd.grad(z.abs().square().sum(), (e, j))
                    self.assertEqual(sim.grid_stats["blocks_factored"] > 0, interleave)
                    torch.testing.assert_close(
                        tuple(v.cpu() for v in actual), expected, rtol=1e-9, atol=1e-12
                    )

    def test_forward_and_adjoint_factor_caches_are_independent(self):
        sim = make_sim(fdfd_hz, self.eps, "resident", reuse_fixed=True)
        for step in range(3):
            e = self.eps.clone()
            if step:
                e[8, 9] += 0.5
            sim.eps_r = e.requires_grad_()
            j = (self.sources * (step + 1)).requires_grad_()
            for direction in ("forward", "adjoint"):
                if direction == "forward":
                    z = sim.solve_many(j)[2]
                else:
                    actual = torch.autograd.grad(z.abs().square().sum(), (e, j))
                stats = sim.grid_stats
                if step == 2:
                    self.assertEqual(stats["blocks_factored"], 0)
                elif step == 1:
                    self.assertGreater(stats["blocks_reused"], 0)
            ref = make_sim(fdfd_hz, e, "scipy").solve_many(j)[2]
            expected = torch.autograd.grad(ref.abs().square().sum(), (e, j))
            torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-11)
