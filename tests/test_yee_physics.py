"""Physical invariants on the staggered lattice, independent of solver gradients."""

import unittest

import torch

from ceviche import fdtd
from ceviche.utils import grid_center_to_xyz, grid_xyz_to_center


def loop_field(width, steps, *, uniform=False):
    # A circulating impulse on four edges centers Hz on a single face.
    n = 24
    m = n // 2 - 1
    eps = torch.full((n, n, 1), 4.0, dtype=torch.float64)
    if not uniform:
        eps[7:17, 7:17] = 8
    j = eps.new_zeros((steps, *eps.shape))
    j[0, m, m] = 1
    sources = {"Jx": j - j.roll(1, 2), "Jy": j.roll(1, 1) - j}
    return fdtd(eps, 23e-9, (width, width, 0)).run(sources)["Hz"]


class TestYeePhysics(unittest.TestCase):
    def assert_even(self, field, staggered):
        self.assertGreater(field.norm().item(), 1e-9)
        for axis in range(field.ndim):
            mirror = field.flip(axis)
            if axis in staggered:
                mirror = mirror.roll(-1, axis)
            self.assertLess(float((field - mirror).norm() / field.norm()), 1e-11)

    def test_edge_coordinates_and_transpose(self):
        eps = torch.arange(1, 61, dtype=torch.float64).reshape(3, 4, 5)
        sim = fdtd(eps, 23e-9, (0, 0, 0))
        edges = grid_center_to_xyz(eps)
        test = [torch.sin((i + 1) * eps) for i in range(3)]
        back = grid_xyz_to_center(*test)
        for i, coeff in enumerate((sim.eps_xx, sim.eps_yy, sim.eps_zz)):
            nxt = torch.cat((eps.narrow(i, 1, eps.shape[i] - 1), eps.narrow(i, 0, 1)), i)
            torch.testing.assert_close(coeff, (eps + nxt) / 2)
            torch.testing.assert_close(edges[i], coeff)
            torch.testing.assert_close((test[i] * edges[i]).sum(), (back[i] * eps).sum())

    def test_dielectric_box_2d(self):
        self.assert_even(loop_field(0, 96), (0, 1))

    def test_pml_mirror_symmetry(self):
        self.assert_even(loop_field(5, 140, uniform=True), (0, 1))
        # A centered sheet after the first pulse has entered the layers.
        eps = torch.ones((101, 1, 1), dtype=torch.float64)
        sim = fdtd(eps, 23e-9, (12, 0, 0))
        j = eps.new_zeros((205, *eps.shape))
        t = torch.arange(len(j), dtype=eps.dtype) - 28
        j[:, 50, 0, 0] = torch.exp(-0.5 * (t / 7) ** 2) * torch.cos(t * 0.36)
        self.assert_even(sim.run({"Jz": j})["Ez"], ())

    def test_pml_corners_replay(self):
        rng = torch.Generator().manual_seed(489)
        eps = (1 + torch.rand((9, 8, 7), generator=rng, dtype=torch.float64)).requires_grad_()
        sources = {
            "J" + a: torch.randn(
                (38, *eps.shape), generator=rng, dtype=eps.dtype, requires_grad=True
            )
            for a in "xyz"
        }
        sim = fdtd(eps, 23e-9, (3, 1, 2))
        gradients = []
        for reverse in (False, True):
            fields = sim.run(sources, reversible=reverse)
            loss = sum(v.square().sum() for v in fields.values())
            gradients.append(torch.autograd.grad(loss, (eps, *sources.values())))
        for direct, replay in zip(*gradients):
            torch.testing.assert_close(direct, replay, rtol=1e-10, atol=1e-10)

    def test_dielectric_box_3d(self):
        for axis, name in enumerate("xyz"):
            shape = [13, 13, 13]
            shape[axis] = 14
            eps = torch.full(shape, 3.0, dtype=torch.float64)
            eps[3:-3, 3:-3, 3:-3] = 7
            j = eps.new_zeros((60, *shape))
            j[0, 6, 6, 6] = 1
            field = fdtd(eps, 23e-9, (0, 0, 0)).run({"J" + name: j})["E" + name]
            self.assert_even(field, (axis,))
