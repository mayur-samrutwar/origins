"""Validate the rotor potential, trajectories and reported one-collision rates."""

import csv
import json
import unittest
from pathlib import Path

import numpy as np

from helium_compare import score
from helium_dynamics import Engine, draw
from helium_hybrid import guard, inputs, label
from helium_points import ROOT
from helium_run import digest
from helium_surface import audit, evaluate, fit, read

NATIVE = any(Path("build").glob("helium.*"))


class Helium(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = read(ROOT / "points.jsonl")
        cls.curve = fit(cls.data)

    def test_holdout(self):
        output = audit()
        self.assertEqual(output["all"]["n"], 64)
        self.assertLess(output["below_200_meV"]["rms_eV"], 0.001)
        altered = {k: (v * 3.7 if k.startswith("test-") else v) for k, v in self.data.items()}
        np.testing.assert_allclose(fit(altered).c, self.curve.c, atol=1.0e-12, rtol=1.0e-11)
        self.assertLess(max(map(abs, output["direct_minus_df_eV"].values())), 0.0002)

    def test_symmetries_and_derivatives(self):
        a = 2 * np.pi / 3
        R = np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])
        for p in ([1.95, 1.0, 1.9], [2.6, 0.1, 2.3], [0.2, 0.1, 4.1], [1.0, 0.3, 9.0]):
            x = np.array(p)
            v, f = evaluate(self.curve, x)
            for q in (R, np.diag([1.0, -1.0, 1.0]), -np.eye(3)):
                v2, f2 = evaluate(self.curve, q @ x)
                self.assertAlmostEqual(v, v2, places=11)
                np.testing.assert_allclose(f2, q @ f, atol=1.0e-11)
            for axis in np.eye(3):
                h = 1.0e-5
                fd = (
                    evaluate(self.curve, x - h * axis)[0] - evaluate(self.curve, x + h * axis)[0]
                ) / (2 * h)
                self.assertAlmostEqual(f @ axis, fd, places=7)
        with self.assertRaises(ValueError):
            evaluate(self.curve, np.array([1.0, 0.0, 0.0]))

    @unittest.skipUnless(NATIVE, "compile with sh native/build_helium.sh")
    def test_native_replay(self):
        engine = Engine()
        for x in ([0.2, -1.4, 2.6], [0.2, 0.9, 3.0], [0.2, 0.1, 9.0]):
            v, f = evaluate(self.curve, np.array(x))
            np.testing.assert_allclose(engine.field(x), np.r_[v, f], atol=1.0e-11, rtol=1.0e-10)
        case = ROOT / "reference" / "515-24.npz"
        with np.load(case, allow_pickle=False) as f:
            meta = json.loads(str(f["meta"]))
            reference = f["values"][:64]
        x = draw(515, 24, meta["n"])
        y = engine.run(x[:64])
        np.testing.assert_allclose(reference, y, rtol=1.0e-6, atol=1.0e-8)
        self.assertLess(np.max(abs(y[:, 1])), 2.0e-6)

    def test_all_models_and_archives(self):
        rows, results = score(ROOT)
        archived = json.loads((ROOT / "transfer.json").read_text())
        self.assertEqual(archived, results)
        self.assertEqual(archived["n"], 147456)
        self.assertEqual(archived["unfinished"], 5)
        self.assertGreater(archived["runs"]["reference"]["closest_A"], 2.15)
        self.assertGreater(
            archived["runs"]["reference"]["peak_drift_eV"],
            archived["runs"]["half"]["peak_drift_eV"],
        )
        with (ROOT / "transfer.csv").open() as f:
            saved = list(csv.DictReader(f))
        for old, new in zip(saved, rows, strict=True):
            for key in new:
                self.assertAlmostEqual(float(old[key]), new[key], places=18)
            self.assertGreater(new["crossings"], 0)
            self.assertGreater(new["heating_above_excess"], 0)
            self.assertLess(new["wilson_high"], new["statistical"])

    def test_outliers(self):
        followup = json.loads((ROOT / "followup.json").read_text())
        self.assertEqual(len(followup["cases"]), 7)
        for c in followup["cases"]:
            a, b = c["at_0.125_fs"], c["at_0.0625_fs"]
            self.assertEqual(a[-1], 1.0)
            self.assertEqual(b[-1], 1.0)
            self.assertEqual(a[0] < -c["excess_eV"], b[0] < -c["excess_eV"])
            if c["status"] == 0:
                self.assertGreater(b[4] * 0.0625, 12000)
                self.assertGreater(b[0], -c["excess_eV"])

    def test_fresh_gpu_comparison(self):
        report = json.loads((ROOT / "hybrid.json").read_text())
        timing = json.loads((ROOT / "timing.json").read_text())
        self.assertEqual(timing["input_sha256"], report["input_sha256"])
        self.assertEqual(timing["dt_fs"], 0.5)
        self.assertEqual(timing["classification_differences"], [0, 0, 0])
        ratio = np.median(timing["elapsed_s"]["cpu"]) / np.median(timing["elapsed_s"]["hybrid"])
        self.assertAlmostEqual(ratio, timing["median_ratio"])
        x, threshold = inputs()
        self.assertEqual(digest(x), report["input_sha256"])
        with np.load(ROOT / "hybrid.npz", allow_pickle=False) as f:
            gpu, ref = f["metal"], f["reference"]
            np.testing.assert_allclose(threshold, f["threshold"])
        mask = guard(gpu, threshold)
        self.assertEqual(mask.sum(), report["n_rechecked"])
        self.assertLess(mask.mean(), 0.1)
        self.assertEqual(
            int(((label(gpu, threshold) != label(ref, threshold)) & ~mask).sum()),
            report["hybrid_disagreements"],
        )
