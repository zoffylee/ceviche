"""Physical invariants on the staggered lattice, independent of solver gradients."""

import math
import unittest

import torch

from ceviche import fdtd
from ceviche.constants import C_0, EPSILON_0
from ceviche.derivatives import curl_E, curl_H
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

    def test_all_components_at_yee_positions(self):
        # Sample three periodic components at their physical edge/face
        # coordinates. Compare with analytic staggered Fourier derivatives.
        n = (8, 9, 10)
        pos = torch.stack(
            torch.meshgrid(*(torch.arange(m, dtype=torch.float64) for m in n), indexing="ij")
        )
        k = 2 * math.pi * torch.tensor([1 / 8, -2 / 9, 3 / 10], dtype=pos.dtype)
        amplitude = torch.tensor([0.7, -1.4, 0.9], dtype=pos.dtype)
        phase = (k[:, None, None, None] * pos).sum(0)
        symbol = 2 * torch.sin(k / 2)
        curl_amplitude = torch.linalg.cross(symbol, amplitude)
        edge = k / 2
        face = edge.sum() - edge
        for op, origin, dest in ((curl_E, edge, face), (curl_H, face, edge)):
            field = [amplitude[i] * torch.sin(phase + origin[i]) for i in range(3)]
            for i in range(3):
                expected = curl_amplitude[i] * torch.cos(phase + dest[i])
                torch.testing.assert_close(op(i, *field, 1.0), expected, rtol=0, atol=1e-13)

    def test_periodic_curl_gauss_and_leapfrog_energy(self):
        rng = torch.Generator().manual_seed(351)
        eps = 1 + 5 * torch.rand((9, 8, 7), generator=rng, dtype=torch.float64)
        sim = fdtd(eps, 23e-9, (0, 0, 0))
        current, h = torch.randn((2, 3, *eps.shape), generator=rng, dtype=eps.dtype)
        ce = torch.stack([curl_E(i, *current, sim.dL) for i in range(3)])
        ch = torch.stack([curl_H(i, *h, sim.dL) for i in range(3)])
        torch.testing.assert_close((ce * h).sum(), (current * ch).sum(), rtol=1e-12, atol=1e-8)

        def divergence(v, shift):
            return sum(component.roll(shift, i) - component for i, component in enumerate(v))

        sim.forward(*current)
        initial = sum((sim.fields["E" + a] * current[i]).sum() for i, a in enumerate("xyz"))
        for _ in range(64):
            old = sim.fields
            new = sim.forward()
            # The two magnetic fields straddle the electric time level.
            energy = sum(
                (old["E" + a] * old["D" + a] + old["H" + a] * new["H" + a]).sum() for a in "xyz"
            )
            torch.testing.assert_close(energy, initial, rtol=1e-12, atol=1e-12)
        div_d = divergence([sim.fields["D" + a] for a in "xyz"], 1)
        div_h = divergence([sim.fields["H" + a] for a in "xyz"], -1)
        torch.testing.assert_close(div_d, divergence(current, 1), rtol=0, atol=1e-12)
        torch.testing.assert_close(div_h, torch.zeros_like(div_h), rtol=0, atol=1e-12)

    def test_cfl_material_and_normalized_current(self):
        eps = torch.full((8, 8, 8), 0.1, dtype=torch.float64)
        with self.assertRaisesRegex(ValueError, "CFL"):
            fdtd(eps, 23e-9, (0, 0, 0))
        with self.assertRaisesRegex(ValueError, "real"):
            fdtd(eps + 1j, 23e-9, (0, 0, 0), dtype=torch.float64)
        sim = fdtd(eps, 23e-9, (0, 0, 0), courant=0.15)
        with self.assertRaisesRegex(ValueError, "CFL"):
            sim.eps_r = eps / 2
        with self.assertRaises(ValueError):
            sim.dL = 0
        self.assertEqual(sim.dL, 23e-9)
        self.assertAlmostEqual(C_0 * sim.dt / sim.dL, 0.15)
        impulse = torch.zeros_like(eps)
        impulse[4, 4, 4] = 1
        fields = sim.forward(Jx=impulse)
        torch.testing.assert_close(fields["Dx"], impulse)
        torch.testing.assert_close(fields["Ex"], impulse / eps)
        for _ in range(63):
            sim.forward()
        self.assertLess(sim.Ex.abs().max().item(), 20)
        # A single active dimension has a less restrictive bound.
        fdtd(eps[:, 0, 0], 23e-9, (0, 0, 0))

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

    def test_discrete_pml_frequency_response(self):
        # q is a one-step delay. Compare the transfer function of the
        # actual two running sums against the bilinear UPML stretch.
        sim = fdtd(torch.ones((8, 7, 6), dtype=torch.float64), 23e-9, (3, 2, 1))
        for phase in (0.08, 0.7, 2.2):
            q = complex(torch.exp(torch.tensor(-1j * phase, dtype=torch.complex128)))
            integral = sim.dt * (1 + q) / (2 * (1 - q))
            for family, sign in (("H", -1), ("D", 1)):
                for i, axis in enumerate("xyz"):
                    key = family + axis
                    factors = [1 + s * integral / EPSILON_0 for s in sim._sigmas[key]]
                    sj, sk = factors[(i + 1) % 3], factors[(i + 2) % 3]
                    expected = factors[i] / (sj * sk)
                    u, v, r, t = sim._coeffs[key]
                    response = (v + r / (1 - q)) / (1 - u * q - t * q / (1 - q))
                    observed = response * (1 - q) / (sign * C_0 * sim.dt)
                    torch.testing.assert_close(observed, expected, rtol=1e-12, atol=1e-12)

    def test_pml_pulse_against_expanded_domain(self):
        # Include oblique incidence at corners and both H components.
        # In the larger domain even a vacuum wave cannot wrap back into
        # the 31x31 observation window in 420 steps (121.25 cells).
        def trace(size, width):
            eps = torch.ones((size, size, 1), dtype=torch.float64)
            sim = fdtd(eps, 23e-9, (width, width, 0))
            j = torch.zeros_like(eps)
            mid = size // 2
            j[mid, mid] = 1
            view = slice(mid - 15, mid + 16)
            history = []
            for t in range(-52, 368):
                pulse = math.exp(-0.5 * (t / 13) ** 2) * math.sin(0.15 * t)
                history.append(sim.forward(Jz=j * pulse)["Ez"][view, view, 0].clone())
            return torch.stack(history)

        reference = trace(181, 0)
        error = (trace(73, 16) - reference).norm() / reference.norm()
        self.assertLess(error.item(), 1e-5)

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
