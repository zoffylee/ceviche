import unittest

import torch
from torch.autograd.graph import saved_tensors_hooks

from ceviche.fdtd import fdtd


class TestTorchFDTD(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)
        self.eps = 1.5 + torch.rand((6, 5, 3), dtype=torch.float64)
        self.sources = torch.randn((12, 6, 5, 3), dtype=torch.float64) * 0.1

    def objective(self, eps, source, checkpoint_steps=0, field="Ez"):
        sim = fdtd(eps, 80e-9, [2, 2, 1])
        return sim.run({"Jz": source}, checkpoint_steps=checkpoint_steps)[field].square().sum()

    def test_electric_magnetic_forward_reverse_and_numerical_gradients(self):
        for field in ["Ex", "Ey", "Ez", "Hx", "Hy", "Hz"]:
            eps = self.eps.detach().requires_grad_()
            source = self.sources.detach().requires_grad_()
            direction, ds = torch.randn_like(eps), torch.randn_like(source)
            fn = lambda e, s, field=field: self.objective(e, s, field=field)
            loss = fn(eps, source)
            ge, gs = torch.autograd.grad(loss, (eps, source))
            reverse = (ge * direction).sum() + (gs * ds).sum()
            forward = torch.func.jvp(fn, (eps, source), (direction, ds))[1]
            h = 1e-5
            numerical = (
                fn(eps + h * direction, source + h * ds) - fn(eps - h * direction, source - h * ds)
            ) / (2 * h)
            torch.testing.assert_close(reverse, forward, rtol=1e-8, atol=1e-12)
            torch.testing.assert_close(reverse, numerical, rtol=1e-5, atol=1e-10)

    def test_checkpoint_reversible_fields_gradients_and_cuda_parity(self):
        results = []
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for options in [
                {},
                {"checkpoint_steps": 4},
                {"checkpoint_steps": 7},
                {"reversible": True},
            ]:
                eps = self.eps.to(device).detach().requires_grad_()
                source = self.sources.to(device).detach().requires_grad_()
                sim = fdtd(eps, 80e-9, [2, 2, 1])
                fields = sim.run({"Jz": source}, **options)
                loss = torch.stack([f.square().sum() for f in fields.values()]).sum()
                grads = torch.autograd.grad(loss, (eps, source))
                self.assertEqual(fields["Ez"].device, eps.device)
                results.append([x.detach().cpu() for x in (*fields.values(), *grads)])
        for result in results[1:]:
            for expected, actual in zip(results[0], result):
                torch.testing.assert_close(actual, expected, rtol=1e-8, atol=1e-12)

    def test_reversible_material_and_three_currents_finite_difference(self):
        eps = self.eps.requires_grad_()
        sources = torch.randn((3, 19, 6, 5, 3), dtype=eps.dtype, requires_grad=True)
        de, dj = torch.randn_like(eps), torch.randn_like(sources)

        def loss(e, j, reverse):
            currents = dict(zip(("Jx", "Jy", "Jz"), j.unbind()))
            fields = fdtd(e, 50e-9, (1, 1, 1)).run(currents, reversible=reverse)
            return sum(fields[k].square().sum() for k in ("Ey", "Dz", "Hx"))

        ge, gj = torch.autograd.grad(loss(eps, sources, True), (eps, sources))
        with torch.no_grad():
            h = 1e-5
            plus = loss(eps + h * de, sources + h * dj, False)
            minus = loss(eps - h * de, sources - h * dj, False)
            projected = (ge * de).sum() + (gj * dj).sum()
            torch.testing.assert_close(projected, (plus - minus) / (2 * h), rtol=1e-6, atol=1e-10)

    def test_reversible_long_pulse_reaches_pml(self):
        cells, steps = 96, 384
        x = torch.arange(cells, dtype=torch.float64) - cells // 2
        j = torch.zeros((steps, cells, 1, 1), dtype=x.dtype)
        j[0, :, 0, 0] = torch.cos(x * 0.5) * torch.exp(-0.5 * (x / 6) ** 2)
        j.requires_grad_()
        eps = torch.ones_like(j[0], requires_grad=True)
        energies = []
        for width in (0, 12):
            sim = fdtd(eps, 50e-9, [width, 0, 0])
            for reverse in (False, True):
                fields = sim.run({"Jz": j}, reversible=reverse)
                energy = (fields["Ez"].square() + fields["Hy"].square()).sum()
                grads = torch.autograd.grad(energy, (eps, j))
                if not reverse:
                    reference = grads
                    energies.append(energy.item())
                else:
                    self.assertEqual(energy.item(), energies[-1])
                    for actual, expected in zip(grads, reference):
                        error = (actual - expected).norm() / expected.norm()
                        self.assertLess(error.item(), 1e-6)
        self.assertLess(energies[1], 1e-4 * energies[0])

    def test_reversible_source_only_and_simulator_reuse(self):
        j = self.sources.requires_grad_()
        sim = fdtd(self.eps, 80e-9, [2, 1, 0])
        ref = sim.run({"Jx": j})["Hy"].square().sum()
        expected = torch.autograd.grad(ref, j)[0]
        loss = sim.run({"Jx": j}, reversible=True)["Hy"].square().sum()
        sim.npml = [0, 0, 0]
        sim.dL = 90e-9
        for retain in (True, False):
            actual = torch.autograd.grad(loss, j, retain_graph=retain)[0]
            torch.testing.assert_close(actual, expected)

    def test_reversible_saved_storage_grows_only_at_the_boundary(self):
        eps = torch.ones((24, 6, 1), dtype=torch.float64, requires_grad=True)
        # Both lengths share the same backing source storage. Count physical
        # bytes so that broadcast views of missing currents don't count as copies.
        source = torch.randn((12, *eps.shape), dtype=eps.dtype)

        def saved_bytes(steps, width):
            sizes = {}

            def pack(tensor):
                storage = tensor.untyped_storage()
                sizes[storage.data_ptr()] = storage.nbytes()
                return tensor.detach()

            sim = fdtd(eps, 50e-9, [width, 0, 0])
            with saved_tensors_hooks(pack, lambda tensor: tensor):
                sim.run({"Jz": source[:steps]}, reversible=True)
            return sum(sizes.values())

        self.assertEqual(saved_bytes(12, 0), saved_bytes(4, 0))
        growth = saved_bytes(12, 2) - saved_bytes(4, 2)
        self.assertGreater(growth, 0)
        self.assertLess(growth, 8 * eps.numel() * eps.element_size())

    def test_reversible_edge_cases(self):
        eps = self.eps.requires_grad_()
        sim = fdtd(eps, 80e-9, [0, 0, 0])
        for steps in (0, 1, 12):
            source = {"Jz": self.sources[:steps]}
            with torch.no_grad():
                expected = sim.run(source)
                actual = sim.run(source, reversible=True)
                self.assertEqual(sim.t_index, steps)
                for key in expected:
                    torch.testing.assert_close(actual[key], expected[key])
        sim.run({"Jz": self.sources[:1]}, reversible=True)["Ez"].sum().backward()
        assert eps.grad is not None
        self.assertGreater(eps.grad.norm().item(), 0)
        for options in ({"checkpoint_steps": 1}, {"reset": False}):
            with self.assertRaisesRegex(ValueError, "reversible"):
                sim.run({"Jz": self.sources}, reversible=True, **options)

    def test_reset_continuation_and_step_equivalence(self):
        sim = fdtd(self.eps, 80e-9, [2, 2, 1])
        expected = sim.run({"Jz": self.sources})
        sim.initialize_fields()
        actual = sim.fields
        for source in self.sources:
            actual = sim.forward(Jz=source)
        for key in expected:
            torch.testing.assert_close(actual[key], expected[key])
        sim.run({"Jz": self.sources[:5]})
        actual = sim.run({"Jz": self.sources[5:]}, reset=False, checkpoint_steps=3)
        self.assertEqual(sim.t_index, 12)
        for key in expected:
            torch.testing.assert_close(actual[key], expected[key])
        sim.eps_r = self.eps * 2
        self.assertEqual(sim.t_index, 0)
        self.assertEqual(sim.Ez.count_nonzero(), 0)

    def test_validation(self):
        with self.assertRaises(ValueError):
            fdtd(-self.eps, 80e-9, [2, 2, 1])
        with self.assertRaises(ValueError):
            fdtd(self.eps.to(torch.complex128), 80e-9, [2, 2, 1])
        sim = fdtd(self.eps, 80e-9, [2, 2, 1])
        with self.assertRaises(ValueError):
            sim.run({"Jz": torch.ones((2, 3))})
        with self.assertRaises(ValueError):
            sim.forward(Jz=self.eps.to(torch.complex128))


if __name__ == "__main__":
    unittest.main()
