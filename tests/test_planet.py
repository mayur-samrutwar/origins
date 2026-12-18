"""Full-atmosphere inventory, falsification controls, and optical checks."""

import argparse
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.linalg import expm

from origins.planet import EARTH_TARGET, Atmosphere, Settings, elemental, unpack
from origins.sky_native import LIB
from origins.solar import MD, transport
from origins.weak_absorption import repair
from planet import atom_integer, export_cell, verified
from planet_web import dataset
from sample_exposure import compare, exposure

ARCHIVE = Path(__file__).resolve().parents[1] / "evidence/planet"


class World(unittest.TestCase):
    def test_integer_target_and_shape(self):
        target = 225 * 10**42 + 1
        self.assertEqual(atom_integer("2.25e44"), EARTH_TARGET)
        self.assertEqual(atom_integer(str(target)), target)
        for bad in ("nan", "inf", "-2", "1.001e2", str(target) + ".1", "1e9999999"):
            with self.assertRaises(argparse.ArgumentTypeError):
                atom_integer(bad)
        s = Atmosphere(Settings(atoms=target, angles=4, steps=1, sun=0))
        self.assertEqual(s.state.shape[:2], (5, 100))
        self.assertEqual(int(s.baseline.sum()), target)
        for reaction in s.equations:
            self.assertTrue(all(n == 0 for n in elemental(unpack(reaction)).values()))
        self.assertAlmostEqual(s.fraction.sum(), 1.0)
        self.assertAlmostEqual(s.fraction @ s.mu, 0.25)
        self.assertTrue(np.array_equal(s.run().state, s.initial))

    def test_invalid_conditions(self):
        for settings in [
            Settings(steps=0),
            Settings(atoms=2.25e44),
            Settings(angles=0),
            Settings(surface_bar=1.0),
            Settings(atoms=None),
            Settings(co2=1.0),
            Settings(sun=float("nan")),
            Settings(radius_km=-3.0),
        ]:
            with self.assertRaises(ValueError):
                Atmosphere(settings)

    def test_area_and_pressure_scaling(self):
        old = Settings(atoms=None, surface_bar=1.0, angles=2, steps=1)
        a = Atmosphere(old)
        b = Atmosphere(replace(old, radius_km=2 * old.radius_km))
        c = Atmosphere(replace(old, gravity=2 * old.gravity))
        self.assertAlmostEqual(a.pressure_bar, 1.0)
        self.assertAlmostEqual(b.target / a.target, 4.0)
        self.assertAlmostEqual(c.target / a.target, 0.5)
        self.assertAlmostEqual(b.incident / a.incident, 4.0)
        self.assertAlmostEqual(b.scale / a.scale, 1.0)
        self.assertTrue(np.all(Atmosphere(replace(old, co2=0.0)).initial[..., 1] == 0))

    def test_actual_exposure(self):
        a = Atmosphere(Settings(angles=1, steps=2, bin_nm=0.2)).run()
        r = a.report()
        self.assertEqual(r["initial_atoms"], r["final_atoms"])
        self.assertEqual(sum(r["initial_atoms"].values()), EARTH_TARGET)
        self.assertEqual(a.state.dtype, object)
        self.assertTrue(np.array_equal(a.state[0], a.initial[0]))
        self.assertFalse(np.array_equal(a.state[1], a.initial[1]))
        self.assertTrue(a.state.min() >= 0)
        self.assertGreater(r["primary_dissociations"], 0)
        self.assertLess(r["primary_dissociations"], r["incident_photons"])
        self.assertLess(r["max_relative_photon_residual"], 1.0e-8)
        self.assertGreater(r["final"]["CO"], 0)
        self.assertEqual(r["initial"]["CO2"] - r["final"]["CO2"], r["final"]["CO"])
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "model"
            a.save(out)
            report, _ = verified(out)
            self.assertEqual(report["atom_target"], EARTH_TARGET)
            # Tampered reports must fail even if the data files are intact.
            report["channels"][a.photo[1]] += 1
            (out / "summary.json").write_text(json.dumps(report))
            with self.assertRaises(ValueError):
                verified(out)

    def test_saved_balances(self):
        data = {name: verified(ARCHIVE / name)[0] for name in ("target", "bar", "dark", "no_ozone")}
        self.assertEqual(data["target"]["atom_target"], EARTH_TARGET)
        self.assertEqual(data["target"]["cells"], 900)
        self.assertEqual(data["dark"]["initial"], data["target"]["initial"])
        self.assertEqual(data["dark"]["initial"], data["dark"]["final"])
        self.assertEqual(data["dark"]["primary_dissociations"], 0)
        self.assertEqual(data["no_ozone"]["initial"]["O3"], 0)
        self.assertAlmostEqual(data["bar"]["surface_bar"], 1.0)
        self.assertNotEqual(data["bar"]["atom_target"], EARTH_TARGET)

    def test_bridge(self):
        with tempfile.TemporaryDirectory() as d:
            for key, layer in [("surface", 0), ("upper", 60)]:
                out = Path(d) / (key + ".json")
                export_cell(ARCHIVE / "target", out, 8, layer)
                self.assertEqual(out.read_bytes(), (ARCHIVE / out.name).read_bytes())
                data = json.loads(out.read_text())
                self.assertEqual(data["atoms_global"], EARTH_TARGET)
                self.assertAlmostEqual(data["altitude_km"], layer + 0.5)
                self.assertGreater(data["particles"]["N2"], 0)

    def test_viewer_keeps_exact_counts(self):
        view = dataset(ARCHIVE / "target")
        self.assertEqual(view["atoms"], str(EARTH_TARGET))
        self.assertEqual(len(view["cells"]), 900)
        self.assertEqual(sum(int(row[4]) for row in view["cells"]), EARTH_TARGET)
        self.assertEqual(sum(int(n) for row in view["cells"] for n in row[5:]), int(view["events"]))
        self.assertTrue(all(isinstance(n, str) for row in view["cells"] for n in row[4:]))
        self.assertTrue(all(int(n) == 0 for row in view["cells"][:100] for n in row[5:]))


class ExposureChecks(unittest.TestCase):
    def test_event_probabilities(self):
        result = exposure({"O2": 2}, {"O2": np.log(2)}, 1.0)
        self.assertAlmostEqual(result["expected_direct_dissociations"], 1.0)
        self.assertAlmostEqual(result["probability_at_least_one"], 0.75)
        tiny = exposure({"A": 17}, {"A": 1.0e-12}, 1.0e-13)
        self.assertAlmostEqual(tiny["probability_at_least_one"] / 1.7e-24, 1.0)
        self.assertEqual(exposure({"A": 10}, {"A": 0.0}, 1.0)["probability_at_least_one"], 0.0)
        with self.assertRaises(ValueError):
            exposure({"X": 1}, {"O2": 0.5}, 0.1)

    def test_sample_replay(self):
        expected = json.loads((ARCHIVE / "exposure.json").read_text())
        paths = [ARCHIVE / row["sample"] for row in expected["samples"]]
        actual = compare(ARCHIVE / "target", paths)
        self.assertEqual(actual["cells_sha256"], expected["cells_sha256"])
        self.assertEqual(len(actual["samples"]), 3)
        for x, y in zip(actual["samples"], expected["samples"]):
            self.assertEqual(x["summary_sha256"], y["summary_sha256"])
            for key in (
                "initial_events_per_s",
                "expected_direct_dissociations",
                "probability_at_least_one",
            ):
                self.assertAlmostEqual(x[key] / y[key], 1.0, places=7)
        with self.assertRaisesRegex(ValueError, "different atmospheric cell"):
            compare(ARCHIVE / "bar", paths[:1])


class OpticalChecks(unittest.TestCase):
    def test_weak_absorption_against_ode_integral(self):
        # Independent matrix exponential for one layer with unit incoming beam
        # and no incoming diffuse light. Boundary at the ground is Lambertian.
        for a, r, mu in [
            (1.0e-15, 0.035, 0.7),
            (1.0e-8, 0.1, 0.1),
            (8.0e-7, 0.41, 0.3),
            (1.0e-15, 1.0e-4, 0.08),
            (1.0e-8, 0.0, 0.75),
        ]:
            alb = 0.2
            tau = a + r
            mat = (
                np.array(
                    [
                        [-a - r / 2, r / 2, r * MD / (2 * mu)],
                        [-r / 2, a + r / 2, -r * MD / (2 * mu)],
                        [0.0, 0.0, -tau * MD / mu],
                    ]
                )
                / MD
            )
            boundary = np.array([-alb, 1.0, -alb]) @ expm(mat)
            top = np.array([0.0, -boundary[2] / boundary[1], 1.0])
            intensity = np.array([1 / MD, 1 / MD, 1 / mu])
            exact = quad(lambda t: intensity @ expm(t * mat) @ top, 0.0, 1.0, epsabs=1e-13)[0]
            aa, rr = np.array([[a]]), np.array([[r]])
            p = transport(aa, rr, mu, alb)
            repair(p, aa, rr, mu)
            self.assertAlmostEqual(p["lost"][0, 0] / a, exact, delta=abs(exact) * 2.0e-8)

    @unittest.skipUnless(LIB.exists(), "optional CPU sky backend")
    def test_native_matches_numpy(self):
        s = Settings(angles=2, steps=1, bin_nm=0.2)
        reference = Atmosphere(s)
        fast = Atmosphere(s, threads=2)
        np.testing.assert_allclose(
            fast.light_rates(), reference.light_rates(), rtol=1.0e-8, atol=1.0e-13
        )
        a = fast.run().report()
        b = reference.run().report()
        for key, value in a["channels"].items():
            self.assertLess(abs(value - b["channels"][key]) / max(value, 1), 1.0e-8)
