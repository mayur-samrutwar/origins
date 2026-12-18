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


class Evidence(unittest.TestCase):
    def test_crossing_counts(self):
        from pivot_crossings import measure
        from pivot_run import load

        data = read(ROOT / "crossings.json")
        with np.load(ROOT / "crossings.npz", allow_pickle=False) as saved:
            for r in data["rows"]:
                t = r["T_K"]
                for kind in ("main", "half"):
                    _, y, _ = load(ROOT, kind, t, "combined")
                    counts = saved[f"{kind}_{t}"]
                    self.assertEqual(measure(counts, y, t), r[kind])

    def test_reversed_flux(self):
        from pivot_fit import sha
        from pivot_flux import summarize

        follow = read(ROOT / "follow.json")
        data = read(ROOT / "flux.json")
        self.assertEqual(follow["flux_sha256"], sha(ROOT / "flux.json"))
        self.assertEqual(data["vrc_sha256"], sha(ROOT / "vrc.json"))
        with np.load(ROOT / "follow.npz", allow_pickle=False) as finished:
            for row, long in zip(data["rows"], follow["rows"], strict=True):
                t = row["T_K"]
                with np.load(ROOT / f"flux-{t}.npz", allow_pickle=False) as stored:
                    ids, w = stored["index"], stored["weights"]
                    a, b = stored["inward"], stored["outward"]
                    self.assertEqual(row["inputs_sha256"], str(stored["inputs"]))
                for k, v in summarize(ids, w, a, b).items():
                    self.assertEqual(v, row[k])
                for i, y in enumerate((a, b)):
                    indices = finished[f"ids_{t}_{i}"]
                    np.testing.assert_array_equal(indices, np.flatnonzero(y[:, 2] == 0))
                    y[indices] = finished[f"out_{t}_{i}"]
                for k, v in summarize(ids, w, a, b).items():
                    self.assertEqual(v, long[k])
                self.assertAlmostEqual(
                    long["signed_k"] / long["one_way"],
                    -summarize(ids, w, b, a)["signed_over_one_way"],
                    places=14,
                )

    def test_flux_velocities(self):
        from flex_structure import CONV, KB, MASS
        from pivot_flux import gradient, velocities

        rng = np.random.default_rng(5607)
        n = 16384
        q = planar(1.089, 0.1) + rng.normal(0, 0.025, (n, 4, 3))
        g = gradient(q, 0.4)

        def height(x):
            return x[:, 0, 2] + 0.4 * normal(x)[0][:, 2]

        trial = rng.normal(size=q.shape)
        fd = (height(q + 1e-5 * trial) - height(q - 1e-5 * trial)) / (2e-5)
        np.testing.assert_allclose(fd, (g * trial).sum(axis=(1, 2)), atol=2e-8)
        grad = np.concatenate((-g, g), axis=1)
        v, metric = velocities(rng, 298, grad)
        np.testing.assert_allclose(np.einsum("i,nij->nj", np.tile(MASS, 2), v), 0.0, atol=1e-14)
        normal_speed = -(v * grad).sum(axis=(1, 2)) * np.sqrt(MU * CONV / (KB * 298)) / metric
        self.assertGreater(normal_speed.min(), 0.0)
        self.assertLess(abs(np.mean(normal_speed**2) - 2.0), 0.05)

    def test_rates_and_areas(self):
        from pivot_run import RADIUS
        from pivot_score import assess

        report = assess(ROOT)
        rows = report["rows"]
        for name, summary in report["summary"].items():
            ratios = []
            for row in rows:
                if name == "vrc":
                    item = row["vrc"]
                    k = item["k"]
                else:
                    item = row["trajectories"][name]
                    k = prefactor(row["T_K"], RADIUS) * item["primary"]["hits"] / item["n"]
                    self.assertAlmostEqual(k / item["primary"]["k"], 1.0, places=12)
                self.assertAlmostEqual(k / row["fit"], item["ratio"], places=12)
                ratios.append(max(k / row["fit"], row["fit"] / k))
            self.assertAlmostEqual(summary["mean_fold_error"], math.prod(ratios) ** 0.25, places=12)
        self.assertEqual(report, read(ROOT / "results.json"))

    def test_electronic_checks(self):
        from pivot_validate import ri_controls

        recorded = read(ROOT / "checks.json")
        self.assertEqual(ri_controls(), recorded["ri_minus_conventional_eV"])
        self.assertEqual(recorded["passes"], all(recorded["checks"].values()))
        for data in recorded["models"].values():
            self.assertEqual(data["pair"]["all_eV"]["n"], 16)
            self.assertEqual(data["pair"]["radial_eV_A"]["n"], 4)
            self.assertEqual(data["internal"]["all"]["force_eV_A"]["n"], 64 * 12)


if __name__ == "__main__":
    unittest.main()
