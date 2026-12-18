"""Check the statistical association model and audit its locked results."""

import csv
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.constants import torr
from scipy.linalg import expm

from ethane import run
from ethane_audit import locked, passes
from ethane_cases import conditions
from ethane_model import (
    ROOT,
    B,
    Model,
    collision,
    depth_cm,
    molecules,
    oscillator_counts,
    phase_space,
    weights,
)
from ethane_score import summary
from ethane_survival import propagate


def slow_kernel(rest, start, tau):
    """Directly enumerate internal, bath and final quanta on a tiny grid."""
    size = len(rest)
    # Include the lower boundary and one absorbing bin above the upper boundary.
    expected = np.zeros((size - start, size + 1))
    gas = weights(B, size + 60)
    for i in range(start, size):
        for k in range(i + 1):
            initial = rest[i - k] / sum(rest[: i + 1])
            for y in range(56):
                p_y = gas[y] * math.exp(-y / tau) * (1 - math.exp(-1 / tau)) ** B
                total = k + y
                norm = sum(gas[: total + 1])
                for post in range(total + 1):
                    dest = min(i - k + post, size)
                    expected[i - start, dest] += initial * p_y * gas[total - post] / norm
    return expected


class Association(unittest.TestCase):
    def test_custom_conditions(self):
        ps = [0.0, 0.05, 0.1, 0.5, 1.0, 2.0, 3.1, 4.0, 5.0]
        results = list(run([305.0], ps, ["He"]))
        self.assertEqual([r[1] for r in results], ps)
        self.assertEqual(results[0][3:], (0.0, 0.0, 0.0))
        expected = locked()["predictions"][0]
        self.assertLess(abs(results[6][3] / expected["rate"] - 1), 1.0e-6)
        with self.assertRaises(ValueError):
            list(run([305.0], [-1.0], ["He"]))

    def test_collision_enumeration(self):
        start = 13
        rest = weights(0.5, 21)
        rest[5:] += weights(0.5, 16)
        g = np.cumsum(rest)
        tau = 0.46
        exact = slow_kernel(rest, start, tau)
        P, down, overflow, _, _ = collision(rest, g, start, len(rest) - start, tau)
        np.testing.assert_allclose(P, exact[:, start:-1], atol=2.0e-12, rtol=0)
        np.testing.assert_allclose(down, exact[:, :start].sum(axis=1), atol=2.0e-12, rtol=0)
        np.testing.assert_allclose(overflow, exact[:, -1], atol=2.0e-12, rtol=0)
        self.assertGreater(P[0, 1], 0.0)
        self.assertGreater(P[1, 0], 0.0)
        eq = g[start:] * np.exp(-np.arange(len(P)) / tau)
        np.testing.assert_allclose(eq[:, None] * P, (eq[:, None] * P).T, atol=1.0e-14)

    def test_state_count_and_thermodynamics(self):
        values = np.zeros(41)
        values[0] = 1.0
        for f in (3, 7, 7, 9):
            for i in range(f, len(values)):
                values[i] += values[i - f]
        np.testing.assert_array_equal(oscillator_counts([3, 7, 7, 9], 1, 41), values)
        m = molecules()
        for name, n in (("CH3", 6), ("C2H6", 18)):
            self.assertEqual(len(m[name]["frequencies_cm"]), n)
            self.assertGreater(min(m[name]["frequencies_cm"]), 0.0)
        self.assertGreater(depth_cm(m), 0.0)
        a = phase_space(m, 305, 10.0, 230, "ccsd_t_Eh")
        b = phase_space(m, 715, 10.0, 230, "ccsd_t_Eh")
        # The breakup clock of a given isolated energy grain is bath-independent.
        np.testing.assert_allclose(a[4], b[4], rtol=1.0e-12)
        self.assertGreater(a[4].min(), 0.0)
        self.assertAlmostEqual(a[3].sum(), 1.0)

    def test_direct_and_spectral(self):
        m = Model(molecules(), 305.0)
        self.assertEqual(m.rate(0.0, "He")["rate"], 0.0)
        for gas in ("He", "Ar"):
            prev = 0.0
            for p in (0.02, 3.1, 10.1, 760):
                a = m.rate(p * torr, gas)
                b = m.rate(p * torr, gas, fast=True)
                self.assertLess(abs(a["rate"] / b["rate"] - 1), 1.0e-6)
                self.assertLess(a["rate"], m.high * 1.0e6)
                self.assertGreater(a["rate"], prev)
                prev = a["rate"]
        with self.assertRaises(ValueError):
            m.rate(-1.0, "He")
        with self.assertRaises(ValueError):
            m.rate(10.0, "unsupported")
        with self.assertRaises(ValueError):
            Model(molecules(), 1050.0)

    def test_propagation_with_reactivation(self):
        P = np.array([[0.9, 0.1], [0.4, 0.55]])
        leak = np.array([0.0, 0.05])
        kd = np.array([0.0, 0.25])
        Z = 3.0
        flux = np.ones(1)
        # A third state counts loss through the upper edge. Dissociation
        # remains a separate sink.
        Q = np.zeros((3, 3))
        Q[:2, :2] = Z * (P - np.eye(2)) - np.diag(kd)
        Q[:2, 2] = Z * leak
        exact = expm(Q)[1]
        coarse = propagate(P, leak, 1, flux, kd, Z, 1.0, 16)
        fine = propagate(P, leak, 1, flux, kd, Z, 1.0, 256)
        self.assertLess(np.max(np.abs(exact - fine)), np.max(np.abs(exact - coarse)) / 10.0)
        np.testing.assert_allclose(fine, exact, atol=0.001)
        self.assertLess(fine[0], Z * P[1, 0] / (Z * (1 - P[1, 1]) + kd[1]))

    def test_reject_unpinned_source(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "source.xml"
            path.write_bytes(b"<root/>")
            with self.assertRaises(ValueError):
                conditions(path)

    def test_forecast_reproduction(self):
        main = [x for x in locked()["predictions"] if x["tier"] == "primary"]
        self.assertEqual(len(main), 11)
        for temp in {x["T_K"] for x in main}:
            model = Model(molecules(), temp)
            for r in main:
                if r["T_K"] == temp:
                    k = model.rate(r["P_Pa"], r["gas"])["rate"]
                    self.assertLess(abs(k / r["rate"] - 1.0), 1.0e-6)

    def test_recalculate_score_and_separation(self):
        frozen = locked()
        with (ROOT / "comparison.csv").open() as fh:
            all_rows = list(csv.DictReader(fh))
        self.assertEqual(len(all_rows), 182)
        scored = []
        for raw, pred in zip(all_rows, frozen["predictions"], strict=True):
            self.assertNotIn("observed", pred)
            self.assertNotIn("error", pred)
            self.assertEqual(raw["id"], pred["id"])
            self.assertEqual(float(raw["rate"]), pred["rate"])
            self.assertEqual(raw["tier"], pred["tier"])
            if raw["tier"] == "primary":
                self.assertEqual(raw["gas"], "He")
                scored.append({k: float(raw[k]) for k in ("observed", "rate", "error", "network")})
        result = json.loads((ROOT / "results.json").read_text())
        for k, f in (("forecast", "rate"), ("network", "network")):
            for field, value in summary(scored, f).items():
                self.assertAlmostEqual(value, result["primary"][k][field])
        self.assertEqual(result["primary"]["forecast"]["inside_band"], 1)
        self.assertFalse(result["primary_pass"])
        audit = json.loads((ROOT / "audit.json").read_text())
        self.assertTrue(passes(audit))
        audit["grid_5"]["max_abs_relative"] = 0.051
        self.assertFalse(passes(audit))

    def test_survival_is_separate(self):
        data = json.loads((ROOT / "survival.json").read_text())
        self.assertEqual(data["age_s"], 1.0e-6)
        self.assertEqual(len(data["results"]), 11)
        self.assertLess(data["max_time_difference"], 0.05)
        self.assertLess(data["max_grid_difference"], 0.05)
        first = {p["id"]: p for p in locked()["predictions"]}
        for r in data["results"]:
            self.assertEqual(r["locked_first_passage"], first[r["id"]]["rate"])
            self.assertGreater(r["at_age"], 0.0)
            self.assertLessEqual(r["at_age"], r["locked_first_passage"])
