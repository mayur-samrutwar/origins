"""Independent checks on sampling, flux normalization and the Stage 2 score."""

import csv
import hashlib
import json
import math
import unittest

import numpy as np
from scipy.constants import Boltzmann, torr

from capture_benchmark import checks, compare
from capture_rates import (
    CaptureModel,
    crossing,
    entrance,
    limit,
    load,
    potential,
    surface,
    validate,
)
from capture_surface import BASIS, MONOMER, RADII, ROOT, SEEDS, frame, geometry, samples
from ethane_model import mass, molecules


class Capture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = load()
        cls.grid = surface(cls.table)
        cls.m = molecules()

    def test_sampling(self):
        x = np.array(json.loads(MONOMER.read_text())["xyz_A"])
        samples_list = list(samples())
        self.assertEqual(len(samples_list), 32 * len(SEEDS))
        self.assertEqual(len({tuple(u) for _, u in samples_list}), 128)
        for _, u in samples_list:
            R = frame(u[0], 0.0, u[3])
            np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1.0e-14)
            self.assertAlmostEqual(np.linalg.det(R), 1.0)
            y = geometry(x, u, 3.15)
            self.assertAlmostEqual(np.linalg.norm(y[0] - y[4]), 3.15)
            for part in (y[:4], y[4:]):
                np.testing.assert_allclose(
                    np.linalg.norm(part - part[0], axis=1), np.linalg.norm(x, axis=1), atol=1.0e-14
                )
        self.assertEqual(self.grid[1].shape, (len(RADII), 128))
        self.assertLess(potential(self.table, (BASIS, 3.1, "face")), 0)
        self.assertGreater(potential(self.table, (BASIS, 3.1, "edge")), 0)

    def test_integrity(self):
        contents = list(self.table.values())
        with self.assertRaises(ValueError):
            validate(contents[:-1])
        with self.assertRaises(ValueError):
            validate(contents + [contents[-1]])
        replay = json.loads((ROOT / "replay.json").read_text())
        self.assertLess(replay["max_delta_cm"], 0.02)
        self.assertEqual(len(checks(self.table)["basis_comparisons"]), 36)

    def test_free_and_repulsive_spheres(self):
        a = self.m["CH3"]
        for T in (292.0, 714.0):
            sphere = (
                math.pi
                * (3.5e-10) ** 2
                * math.sqrt(8 * Boltzmann * T / (math.pi * mass(a, a)))
                * 1.0e6
                / 8
            )
            for v in (0.0, 70.0, 200.0):
                val = limit((np.array([3.5]), np.full((1, 10), v)), self.m, T)
                self.assertLess(abs(val["high_cm3_s"] / val["canonical_cm3_s"] - 1), 1.0e-7)
                if not v:
                    self.assertLess(abs(val["high_cm3_s"] / sphere - 1), 1.0e-7)

    def test_angles_averaged_before_minimum(self):
        grid = (np.array([2.0, 3.0]), np.array([[0.0, 30.0], [30.0, 0.0]]))
        flux = crossing(grid, np.array([10.0, 40.0]))
        np.testing.assert_allclose(flux[0], np.array([10.0**4, 40.0**4 + 10.0**4]) * 4.0 / 48)
        self.assertGreater(flux[:, 0].min(), 0.0)
        np.testing.assert_allclose(
            flux, crossing((grid[0], grid[1][:, ::-1]), np.array([10.0, 40.0]))
        )

    def test_detailed_balance_and_pressure(self):
        low = entrance(self.grid, self.m, 292, 10.0, 500)
        high = entrance(self.grid, self.m, 714, 10.0, 500)
        np.testing.assert_array_equal(low[1], high[1])
        self.assertAlmostEqual(low[0].sum(), 1.0)
        model = CaptureModel(self.grid, self.m, 305.0)
        self.assertEqual(model.rate(0.0, "He")["rate"], 0.0)
        for p in (3.1, 6.1, 10.1):
            d = model.rate(torr * p, "He")
            s = model.rate(torr * p, "He", fast=True)
            self.assertLess(abs(d["rate"] / s["rate"] - 1), 1.0e-6)
            self.assertTrue(0.0 < d["rate"] < model.high * 1.0e6)
            self.assertLess(abs(d["rate"] / model.high * 1.0e-6 - d["conditional"]), 1.0e-12)

    def test_recalculate_registered_comparison(self):
        a = json.loads((ROOT / "results.json").read_text())
        self.assertEqual(
            a["surface_sha256"], hashlib.sha256((ROOT / "surface.jsonl").read_bytes()).hexdigest()
        )
        high = {}
        for key, d in a["diagnostics"].items():
            T = int(key)
            hi = limit(self.grid, self.m, T)
            self.assertLess(abs(hi["high_cm3_s"] / d["high_cm3_s"] - 1.0), 1.0e-9)
            self.assertLessEqual(hi["high_cm3_s"], hi["canonical_cm3_s"])
            self.assertAlmostEqual(sum(hi["fraction_by_radius"]), 1.0)
            high[T] = d
        with (ROOT / "pressure.csv").open() as f:
            rows = [
                {k: (v if k == "id" else float(v)) for k, v in r.items() if k != "inside_band"}
                for r in csv.DictReader(f)
            ]
        self.assertEqual(len(rows), 11)
        for t in (305, 515, 715):
            model = CaptureModel(self.grid, self.m, t)
            for r in rows:
                if r["T_K"] == t:
                    k = model.rate(torr * r["torr"], "He")["rate"]
                    self.assertLess(abs(k / r["stage2"] - 1.0), 1.0e-6)
        summary = compare(high, rows)
        for k in (
            "pressure_above",
            "pressure_pass",
            "pressure_inside",
            "high_targets_met",
            "resolution_flag",
        ):
            self.assertEqual(a[k], summary[k])
