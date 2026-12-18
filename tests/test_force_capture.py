"""Stage 4 regression, disjoint sampling, numerical and provenance checks."""

import hashlib
import json
import unittest
from pathlib import Path

import numpy as np

from flex_compare import full_rate
from flex_dynamics import TEMPS, N
from flex_fit import from_lines, model, predict
from flex_structure import ROOT as OLD
from flex_structure import read
from force_fit import MODELS, fields, load_set, path, solve
from force_quantum import subset
from force_run import HALF, PREFIX, SEED, SIZE, load
from force_samples import COUNTS, FAMILIES, ROOT, SEEDS, directions, select
from force_score import assess
from force_validate import displacement, frozen, main, measure, summarize

NATIVE = any((Path("build") / ("flex." + s)).exists() for s in ("dylib", "so"))


class ForceCapture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = frozen()
        cls.train, cls.labels = load_set("train")
        cls.test, cls.reserved = load_set("test")

    def test_pool_indices(self):
        used = set()
        for role in ("train", "test"):
            for t in TEMPS:
                with np.load(ROOT / "pool" / role / f"{t}-large_flex.npz", allow_pickle=False) as f:
                    y = f["values"]
                    cfg = json.loads(str(f["meta"]))
                self.assertEqual(len(y), 1024)
                self.assertEqual(cfg["seed"], SEEDS[role] + t)
                self.assertEqual(
                    hashlib.sha256((OLD / "potential.json").read_bytes()).hexdigest(),
                    cfg["potential_sha256"],
                )
                samples = [r for r in subset(role) if r["T_K"] == t]
                expected = list(select(y, COUNTS[role]))
                for d, (s, _, i, r) in zip(samples, expected, strict=True):
                    key = (d["seed"], i)
                    self.assertNotIn(key, used)
                    self.assertNotEqual(key[0], SEED)
                    used.add(key)
                    self.assertEqual((s, i), (d["stratum"], d["index"]))
                    self.assertEqual(d["status"], y[i, 2])
                    if r is not None:
                        self.assertLessEqual(d["cc_A"], r)
        self.assertEqual(len(used), 144)
        for sample, count in ((self.train, 24), (self.test, 12)):
            self.assertEqual([sum(r["kind"] == k for r in sample) for k in FAMILIES], [count] * 4)

    def test_projection_geometry(self):
        for row in self.train + self.test:
            x = np.array(row["xyz_A"])
            radial, other = directions(x, row["kind"])
            np.testing.assert_allclose(radial, row["radial"], atol=1.0e-12)
            np.testing.assert_allclose(other, row["other"], atol=1.0e-12)
            self.assertAlmostEqual(np.linalg.norm(radial[4]), 1)
            self.assertAlmostEqual(np.linalg.norm(x[4] - x[0]), row["cc_A"])
            self.assertEqual(np.max(abs(other[:4])), 0)
            if row["kind"] == "lateral":
                self.assertAlmostEqual(radial[4] @ other[4], 0)
            if row["kind"] == "tilt":
                np.testing.assert_allclose(
                    np.sum(other[5:] * (x[5:] - x[4]), axis=1), 0, atol=1.0e-12
                )

    def test_force_sign(self):
        for row, y in zip(from_lines(ROOT / "test.jsonl"), self.reserved, strict=True):
            p = [v["interaction_eV"] for v in row["points"]]
            self.assertAlmostEqual(y[1], (p[1] - p[2]) / 0.008, places=9)
            self.assertAlmostEqual(y[2], (p[3] - p[4]) / 0.008, places=9)
        self.assertEqual(N, 8192)
        self.assertGreater(SIZE, N)

    def test_half_displacements(self):
        actual = displacement()
        archived = read(ROOT / "displacement.json")
        for axis in ("radial_eV_A", "other_eV_A"):
            self.assertEqual(actual[axis]["n"], 24)
            self.assertAlmostEqual(actual[axis]["rms"], archived[axis]["rms"], places=9)
        for sample in read(ROOT / "storage.json")["rows"]:
            self.assertLess(sample["max_delta_eV"], 1e-7)
            self.assertLess(max(abs(x) for x in sample["change"]), 1e-5)

    def test_internal_and_outer_diagnostics(self):
        from force_internal import summarize as internal_summary
        from force_transfer import reach, transfer

        extra = read(ROOT / "diagnostics.json")
        for expected, actual in zip(extra["entrance"], reach(ROOT), strict=True):
            self.assertEqual(expected["reached_3.12_A"], actual["reached_3.12_A"])
            self.assertAlmostEqual(
                expected["pass_fraction_given_3.12"], actual["pass_fraction_given_3.12"]
            )
        self.assertEqual(len(transfer()["points"]), 8)
        internal = read(ROOT / "internal.json")
        self.assertEqual(len(internal["records"]), 64)
        summary = internal_summary(internal["records"])
        for label in ("launch", "peak"):
            self.assertAlmostEqual(
                summary[label]["cartesian_force_eV_A"]["rms"],
                internal["summary"][label]["cartesian_force_eV_A"]["rms"],
            )
        checks = read(ROOT / "internal_fd.json")
        self.assertEqual(len(checks), 8)
        for c in checks:
            value = (c["minus_eV"] - c["plus_eV"]) / (2 * c["step_A"])
            self.assertAlmostEqual(value, c["central_eV_A"])
            self.assertLess(abs(value - c["analytic_eV_A"]), 1e-4)

    def test_ridge_reduction(self):
        rng = np.random.default_rng(534)
        for shape in ((23, 54), (64, 21)):
            a = rng.normal(size=shape)
            y = rng.normal(size=len(a))
            estimates = path(a, y, [0.5, 1.0])
            for i, lam in enumerate((0.5, 1.0)):
                analytic = np.linalg.solve(a.T @ a + lam * np.eye(shape[1]), a.T @ y)
                np.testing.assert_allclose(estimates[:, i], analytic, atol=1e-10)

    def test_energy_control_ignores_force_values(self):
        rng = np.random.default_rng(9823)
        a = rng.normal(size=(12, 3, 9))
        b = rng.normal(size=(12, 3))
        anchor = rng.normal(size=(9, 9)), rng.normal(size=9)

        def refit(weight):
            return solve(anchor, np.zeros(9), a, b, np.ones(9), weight, np.ones(12, bool), [1.0])

        energy, forces = refit(0.0), refit(1.0)
        b[:, 1:] += 10
        np.testing.assert_array_equal(energy, refit(0.0))
        self.assertGreater(np.linalg.norm(forces - refit(1.0)), 0.01)
        for key in ("energy", "forces"):
            m = self.models[key]
            self.assertEqual(m["selected"], min(m["cv"], key=lambda x: x["cv_loss"]))
            self.assertEqual(m["selected"]["force_weight"] == 0, key == "energy")

    def test_pair_symmetry(self):
        x = np.stack([r["xyz_A"] for r in self.test])
        for k in MODELS:
            c = model(self.models[k])
            np.testing.assert_allclose(
                predict(x, c), predict(x[:, [4, 7, 6, 5, 0, 1, 3, 2]] + 2.0, c), atol=1e-11
            )
            np.testing.assert_allclose(predict(x, c), fields(self.test)[:, 0] @ c, atol=1e-11)

    def test_electronic_decision(self):
        checks = read(ROOT / "checks.json")
        for k in MODELS:
            estimates = np.array([row[k] for row in checks["rows"]])
            report = summarize(self.test, self.reserved, estimates)
            self.assertEqual(report["pass_all"], checks["summary"][k]["pass_all"])
            err = estimates - self.reserved
            weak = abs(self.reserved[:, 0]) < 0.2
            norms = [
                np.linalg.norm(v) / np.sqrt(len(v)) for v in (err[weak, 0], err[:, 1], err[:, 2])
            ]
            passed = all(v < thr for v, thr in zip(norms, [0.005, 0.05, 0.05], strict=True))
            self.assertEqual(passed, report["pass_all"])

    def test_matched_rates(self):
        actual = assess(ROOT)
        original = read(ROOT / "results.json")
        self.assertEqual(len(actual["groups"]), 12)
        for a, b in zip(actual["groups"], original["groups"], strict=True):
            self.assertAlmostEqual(a["primary"]["k"] * 1e11, b["primary"]["k"] * 1e11, places=9)
            m, y, _ = load(ROOT, "main", a["T_K"], a["model"])
            self.assertEqual(m["n"], SIZE)
            self.assertEqual(a["primary"]["hits"], int((y[:, 2] == 2).sum()))
            self.assertEqual(a["cpu_n"], PREFIX)
            if a["model"] == "forces":
                self.assertEqual(a["half_n"], HALF)
            self.assertAlmostEqual(
                a["primary"]["k"] / full_rate(a["T_K"]), float((y[:, 2] == 2).mean())
            )
            counts = [a["primary"]["hits"]] + [v["hits"] for v in a["surfaces"].values()]
            self.assertEqual(counts, sorted(counts))
            self.assertLessEqual(a["followed"]["k"], a["primary"]["if_all_unresolved_cross"])

    @unittest.skipUnless(NATIVE, "build with sh native/build_flex.sh")
    def test_derivative_agreement(self):
        for m in self.models.values():
            native = measure(self.train, m)
            approx = fields(self.train) @ model(m)
            np.testing.assert_allclose(native, approx, atol=1.0e-6)
        checks = main()
        for r in checks["summary"].values():
            self.assertLess(r["numerical_checks"]["gradient_eV_A"], 1e-6)
            self.assertLess(r["numerical_checks"]["torque_eV"], 1e-10)
