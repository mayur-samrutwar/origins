"""The refined quadrature is separate and nests the original sample."""

import csv
import hashlib
import json
import unittest

import numpy as np
from scipy.constants import torr

from capture_extension import REFINE, extended, grid, grids
from capture_rates import CaptureModel, limit, load, surface
from capture_surface import RADII, ROOT
from ethane_model import molecules


class Extension(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = extended()
        cls.grid = grid(cls.data)
        cls.report = json.loads((ROOT / "refined.json").read_text())

    def test_nested(self):
        views = grids(self.data)
        for orig, view in zip(surface(load()), views["fixed"], strict=True):
            np.testing.assert_array_equal(orig, view)
        self.assertEqual(self.grid[1].shape, (16, 256))
        self.assertEqual(
            self.report["extra_sha256"], hashlib.sha256(REFINE.read_bytes()).hexdigest()
        )
        ix = np.where(np.isin(self.grid[0], RADII))[0]
        np.testing.assert_array_equal(self.grid[1][ix, :], views["angles_only"][1])
        a = self.grid[1].reshape(16, 4, 64)
        np.testing.assert_array_equal(a[:, :, :32].reshape(16, 128), views["radii_only"][1])

    def test_fine_high_rates(self):
        m = molecules()
        for t, entry in self.report["diagnostics"].items():
            val = limit(self.grid, m, int(t))
            self.assertLess(abs(val["high_cm3_s"] / entry["high_cm3_s"] - 1.0), 1.0e-8)
            self.assertLessEqual(val["high_cm3_s"], val["canonical_cm3_s"])
            self.assertGreaterEqual(entry["relative_change"]["angles_only"], -1.0e-12)

    def test_pressure_table(self):
        with (ROOT / "refined.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 11)
        above_ceiling = []
        for t in (305, 515, 715):
            mod = CaptureModel(self.grid, molecules(), t)
            for r in rows:
                if float(r["T_K"]) == t:
                    k = mod.rate(float(r["torr"]) * torr, "He")["rate"]
                    self.assertLess(abs(k / float(r["stage2"]) - 1), 1.0e-6)
                    self.assertLessEqual(k, mod.high * 1.0e6)
                    if float(r["observed"]) - float(r["error"]) > mod.high * 1.0e6:
                        above_ceiling.append(r["id"])
        self.assertEqual(above_ceiling, ["Wang-001", "Wang-002", "Wang-003", "Wang-007"])
