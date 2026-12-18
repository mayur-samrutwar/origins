"""Independent limits, symmetry, gradients and reproducibility for Stage 5."""

import itertools
import math
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from flex_compare import full_rate
from flex_dynamics import Engine
from flex_fit import from_lines
from flex_structure import KB, features, hessian, planar, read
from pivot_fit import PREVIOUS, ROOT, build, correction, load_model
from pivot_response import integrate
from pivot_run import Pivot, params
from pivot_validate import derivatives
from pivot_vrc import MU, Surfaces, minimum_radius, normal, prefactor, search

NATIVE = any(Path("build/pivot." + s).exists() for s in ("so", "dylib"))


class Statistics(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(65421)
        x = planar(1.08) + rng.normal(0, 0.025, (400, 4, 3))
        self.x = (x @ Rotation.random(400, random_state=rng).as_matrix()).reshape(-1, 2, 4, 3)
        self.s = Surfaces(self.x, 298, lambda x: np.zeros(len(x)))

    def test_carbon_limit(self):
        # An unbound carbon-centered coordinate measures carbon velocities.
        # Normalizing those out must recover the hard-sphere COM rate.
        f = self.s.flux(0, 4.0, True)[0]
        self.assertEqual(f["facets"], len(self.x))
        self.assertAlmostEqual(f["k"] / math.sqrt(2 * MU / 12) / full_rate(298), 0.25, places=12)
        self.assertAlmostEqual(prefactor(714, 8) / full_rate(714), 1.0, places=14)

    def test_canonical_radial_minimum(self):
        # For -C6/R^6 the canonical minimum occurs at R^6=3*C6/(k_B T).
        c6 = 4.0**6 * KB * 298 / 3
        self.s.energy = lambda x: -c6 / np.linalg.norm(x[:, 4] - x[:, 0], axis=1) ** 6
        chosen, _ = search(self.s)
        self.assertEqual(chosen["carbon"]["separation_A"], 4.0)
        self.assertLessEqual(chosen["variable"]["k"], chosen["carbon"]["k"])
        self.assertAlmostEqual(
            chosen["carbon"]["k"] / prefactor(298, 4),
            math.exp(1 / 3) * math.sqrt(2 * MU / 12),
            places=12,
        )

    def test_metric_derivative(self):
        x = self.x[:, 0]
        _, g = normal(x)
        fd = np.zeros(len(x))
        for dx in 1e-5 * np.eye(12).reshape(12, 4, 3):
            z = (normal(x + dx)[0][:, 2] - normal(x - dx)[0][:, 2]) / 2e-5
            fd += z * z
        np.testing.assert_allclose(fd, g, atol=1e-9)

    def test_exposed_facets(self):
        d = 0.75
        s = minimum_radius(d)
        with self.assertRaises(ValueError):
            self.s.flux(d, s - 1e-5)
        count = 0
        for idx, r in self.s.facets(d, s):
            lengths = [
                np.linalg.norm(r + d * (j * self.s.b[idx] - i * self.s.a[idx]), axis=1)
                for i, j in itertools.product((-1, 1), repeat=2)
            ]
            np.testing.assert_allclose(np.min(lengths, axis=0), s, atol=1e-12)
            self.assertGreaterEqual(np.min(np.linalg.norm(r, axis=1)), 2.6 - 1e-12)
            count += len(idx)
        self.assertGreater(count, len(self.x))
        self.assertLess(count, len(self.x) * 4)
        brute = 0
        for i, j in itertools.product((-1, 1), repeat=2):
            r = d * (i * self.s.a - j * self.s.b) + [0.0, 0.0, s]
            brute += np.all(
                [
                    np.linalg.norm(r + d * (l * self.s.b - k * self.s.a), axis=1) >= s - 1e-12
                    for k, l in itertools.product((-1, 1), repeat=2)
                ],
                axis=0,
            ).sum()
        self.assertEqual(count, brute)

    def test_surface_hydrogen_permutations(self):
        y = Surfaces(self.x[:, :, [0, 1, 3, 2]], 298, self.s.energy)
        a = self.s.flux(0.4, 3.7, True)[1]
        b = y.flux(0.4, 3.7, True)[1]
        np.testing.assert_allclose(a, b, atol=1e-24)

    def test_single_oscillator_limit(self):
        def alpha(u):
            return np.tile((3 / (1 + (u / 0.42) ** 2))[:, None], (1, 3))

        co, iso = integrate(alpha, 64)
        self.assertAlmostEqual(iso, 0.75 * 3**2 * 0.42, places=11)
        np.testing.assert_allclose(co, [iso, 0, 0, 0, 0], atol=1.0e-13)

    def test_electrical_response(self):
        for row in read(ROOT / "response.json").values():
            np.testing.assert_allclose(row["static_a03"], row["finite_a03"], rtol=5e-4)
            self.assertAlmostEqual(row["c6_iso_au"], row["c6_iso_32_au"], places=5)
            avg = np.array([1, 2 / 3, 1 / 9, 1 / 3, 1 / 9])
            self.assertAlmostEqual(avg @ row["c6_au"], row["c6_iso_au"], places=10)
            self.assertAlmostEqual(avg @ row["repulsion_eV_A5"], 0.0, places=11)


class Fit(unittest.TestCase):
    def test_retrain(self):
        m = load_model()
        again = build()
        self.assertEqual(m["sha256"], again["sha256"])
        for key in ("basis", "internal", "q5", "c6"):
            np.testing.assert_allclose(m[key], again[key], atol=1e-7, rtol=1e-7)
        self.assertFalse(any("test" in path or "rate" in path for path in m["sha256"]))

    def test_hessian_preserved(self):
        fn = correction(load_model())
        ref = planar(read()["r0_A"])
        self.assertLess(abs(fn(ref)), 1e-12)
        self.assertLess(np.max(abs(hessian(fn, ref, 1e-5))), 2e-7)

    def test_disjoint(self):
        for label, n, m in (("pairs", 28, 24), ("monomers", 192, 64)):
            sets = [
                {np.array(r["xyz_A"]).tobytes() for r in from_lines(ROOT / f"{label}_{k}.jsonl")}
                for k in ("train", "test")
            ]
            self.assertEqual(list(map(len, sets)), [n, m])
            self.assertFalse(sets[0].intersection(sets[1]))


@unittest.skipUnless(NATIVE, "Build the native kernels first")
class Native(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Pivot()
        cls.model = load_model()
        cls.p = params(cls.model)

    def test_numerical_derivatives(self):
        errors = derivatives(self.engine, self.model)
        self.assertLess(errors["gradient_eV_A"], 1.0e-6)
        for key in ("net_force_eV_A", "net_torque_eV", "energy_eV"):
            self.assertLess(errors[key], 1.0e-11)

    def test_control_and_permutation(self):
        old = Engine()
        p = params(self.model, "stage4")
        for g in from_lines(PREVIOUS / "train_geometry.jsonl")[::5]:
            x = np.array(g["xyz_A"])
            e, v = old.field(x, p[:612])
            f, u = self.engine.field(x, p)
            self.assertAlmostEqual(f, e, places=12)
            np.testing.assert_allclose(v, u, atol=1e-11)
            order = [4, 6, 5, 7, 0, 3, 2, 1]
            e, v = self.engine.field(x, self.p)
            f, u = self.engine.field(x[order], self.p)
            self.assertAlmostEqual(f, e, places=12)
            np.testing.assert_allclose(v[order], u, atol=1e-11)

    def test_batch_contract(self):
        x = np.array([r["xyz_A"] for r in from_lines(PREVIOUS / "train_geometry.jsonl")])
        expected = [self.engine.field(q, self.p, False)[0] for q in x]
        np.testing.assert_allclose(self.engine.energies(x, self.p), expected, atol=1.0e-12)
        mono = x.reshape(-1, 4, 3)
        expected = features(mono, self.p[0]) @ self.p[1:8] + correction(self.model)(mono)
        np.testing.assert_allclose(self.engine.energies(mono, self.p, True), expected, atol=1e-12)
        with self.assertRaises(ValueError):
            self.engine.field(x[0], self.p[:612])
        with self.assertRaises(ValueError):
            self.engine.energies(mono, self.p)


if __name__ == "__main__":
    unittest.main()
