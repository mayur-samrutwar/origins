"""Portable preparation, monitoring and evidence checks. No GPU or download needed."""

import gzip
import hashlib
import json
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

NATIVE = Path(__file__).resolve().parents[1] / "native"
sys.path.append(str(NATIVE))
from audit import gas_scale, hydrogen_sensitivity, uv_check
from metal import CONTACT, MASS
from parcel import apportion, atmosphere, prepare
from run import SUM, Monitor
from timestep import compare


class ParcelTests(unittest.TestCase):
    def test_atmospheric_samples(self):
        archive = NATIVE.parent / "evidence/planet"
        for name in ("surface", "upper", "large"):
            saved = json.loads((archive / (name + "-gpu") / "summary.json").read_text())
            src = NATIVE.parent / saved["source"]
            meta, state = prepare(src, saved["molecules"], saved["seed"], saved["thermal_geometry"])
            self.assertEqual(meta["source_sha256"], saved["source_sha256"])
            self.assertEqual(meta["atoms_global"], 225 * 10**42)
            self.assertEqual(meta["counts"], saved["counts"])
            self.assertEqual(meta["element_counts"], saved["element_counts"])
            self.assertEqual(meta["internal_velocity_K"], saved["temperature_K"])
            self.assertAlmostEqual(meta["box_A"], saved["box_A"])
            self.assertEqual(len(state["x"]), saved["atoms"])
            self.assertGreater(meta["unrepresented_mole_fraction"], 0)
            self.assertEqual(saved["checked_frames"], saved["steps"] + 1)

    def test_scale(self):
        data = gas_scale()
        self.assertAlmostEqual(data["atoms_per_cm3"] / 1.0e19, 5.232, places=3)
        self.assertAlmostEqual(data["approximate_atmospheric_atoms"] / 1.0e44, 2.250, places=3)
        self.assertLess(data["expected_CH4_per_45056"], 0.1)

    def test_no_forced_trace_species(self):
        for name in ["ambient", "cooling", "hydrogen", "hydrogen-jump", "uv", "dark"]:
            fracs = atmosphere(name)["mole_fractions"]
            for n in (256, 1024, 45056):
                counts = apportion(fracs, n)
                self.assertEqual(sum(counts.values()), n)
                for k, x in fracs.items():
                    self.assertLess(abs(counts.get(k, 0) - x * n), 1)
        self.assertNotIn("CH4", apportion(atmosphere("ambient")["mole_fractions"], 45056))
        self.assertEqual(len(apportion(atmosphere("hydrogen")["mole_fractions"], 45056)), 9)

    def test_no_overlaps(self):
        for case in ["impulse", "hydrogen-jump", "cooling"]:
            meta, state = prepare(case, 1024, 7, True)
            x, ids, sp = state["x"], state["molecule"], state["species"]
            L = meta["box_A"]
            ij = cKDTree(x % L, boxsize=L).query_pairs(2.699999, output_type="ndarray")
            self.assertTrue(np.all(ids[ij[:, 0]] == ids[ij[:, 1]]))
            np.testing.assert_allclose((state["v"] * MASS[sp, None]).sum(axis=0), 0, atol=1.0e-10)
            self.assertTrue(np.all(np.diff(sp) >= 0))
            self.assertEqual(len(state["bonds"]), len(sp) - 1024)
            self.assertEqual(len(np.unique(ids)), 1024)

    def test_reproducibility_and_uv(self):
        a = prepare("impulse", 512, 11)[1]
        b = prepare("impulse", 512, 11)[1]
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])
        data = uv_check()
        self.assertEqual(data["counts_45056"][0], data["counts_45056"][1])
        self.assertLess(data["max_abs_change"], 1.0e-12)

    def test_h2_quantiles(self):
        check = hydrogen_sensitivity()
        self.assertLess(check["max_delta_0p02_grid_A"], 1.0e-5)
        self.assertLess(check["max_delta_1p8_cutoff_A"], 1.0e-3)
        a, b, c = check["distance_A"]
        self.assertLess(a, b)
        self.assertLess(b, c)
        self.assertGreater(a, 0.48)
        self.assertGreater(b, 0.74)
        meta, state = prepare("hydrogen", 1024, 418, True, True)
        self.assertEqual(
            meta["h2_curve_sha256"],
            hashlib.sha256((NATIVE / "inputs/h2.json").read_bytes()).hexdigest(),
        )
        self.assertTrue(np.isfinite(state["x"]).all())

    def test_candidate_persistence_and_gap(self):
        # Synthetic coordinates only test detection logic. No simulator is run.
        m = Monitor(np.array([0, 0]), np.arange(2), np.empty((0, 2), int), 0.25)
        for step in range(205):
            r = 0.72 if step in (0, 2) else (0.95 if step == 1 else 0.78)
            m.inspect(
                np.array([(0, 1, r)], dtype=CONTACT), np.array([[0, 0, 0], [r, 0, 0]]), 22.0, step
            )
        result = m.report()
        self.assertEqual(result["persistent_approaches"], 1)
        self.assertEqual(len(result["events"]), 2)
        self.assertEqual(result["events"][-1]["duration_fs"], 50.5)
        self.assertEqual(result["distinct_molecule_pairs_under_2p5_A"], 1)
        self.assertIsNone(result["outside_guard"])

    def test_original_edges_and_guard(self):
        m = Monitor(np.array([2, 2]), np.array([7, 7]), np.array([[0, 1]]), 0.1)
        for step, d in enumerate([1.1, 2.0, 1.09, 0.85]):
            x = np.array([[0.1, 0, 0], [30.1 - d, 0, 0]])
            m.inspect(np.array([(0, 1, d)], dtype=CONTACT), x, 30.0, step)
        r = m.report()
        self.assertEqual([e["kind"] for e in r["events"]], ["stretch"])
        self.assertEqual(r["outside_guard"]["step"], 3)
        self.assertEqual(r["distinct_molecule_pairs_under_2p5_A"], 0)
        self.assertLess(1.35 * SUM.max(), 2.5)

    def test_water(self):
        water = json.loads((NATIVE / "results/water.json").read_text())
        self.assertEqual(len(water["scenarios"]), 18)
        for row in water["scenarios"]:
            self.assertLess(row["max_relative_inventory_error"], 1.0e-7)
            self.assertLess(abs(row["result"]["charge(eq)"]), 1.0e-8)
            self.assertAlmostEqual(row["result"]["CO2_atm"] * 1.01325, water["pCO2_bar"], places=6)

    def test_archived_parcels(self):
        folders = list((NATIVE / "results").glob("*/summary.json"))
        self.assertGreaterEqual(len(folders), 6)
        for path in folders:
            d = json.loads(path.read_text())
            self.assertEqual(sum(d["counts"].values()), d["molecules"])
            self.assertEqual(sum(d["element_counts"].values()), d["atoms"])
            self.assertEqual(d["checked_frames"], d["steps"] + 1)
            self.assertEqual(
                d["source_sha256"],
                hashlib.sha256((NATIVE.parent / d["source"]).read_bytes()).hexdigest(),
            )
            if "event_archive" in d:
                description = d["event_archive"]
                b = (path.parent / description["file"]).read_bytes()
                self.assertEqual(hashlib.sha256(b).hexdigest(), description["sha256"])
                d["events"] = json.loads(gzip.decompress(b))
                self.assertEqual(len(d["events"]), description["count"])
            for kind in ("approach", "stretch"):
                n = sum(e["kind"] == kind and e["duration_fs"] >= 50 for e in d["events"])
                self.assertEqual(d["persistent_" + kind + "es"], n)
            if d["outside_guard"] is None:
                self.assertEqual(d["steps"], d["planned_steps"])
                self.assertLess(d["max_drift_over_initial_kinetic"], 0.001)

    def test_hot_stretch_endpoint(self):
        folder = NATIVE / "results/hot"
        summary = json.loads((folder / "summary.json").read_text())
        archive = gzip.decompress((folder / "events.json.gz").read_bytes())
        retained = {
            (e["i"], e["j"])
            for e in json.loads(archive)
            if e["kind"] == "stretch" and e["pair"] == "HH" and e["duration_fs"] >= 50
        }
        check = json.loads((folder / "endpoint.json").read_text())
        self.assertEqual(len(retained), summary["persistent_stretches"])
        self.assertEqual({(r["i"], r["j"]) for r in check["records"]}, retained)
        for row in check["records"]:
            self.assertAlmostEqual(
                row["relative_kinetic_eV"] + row["electronic_eV"], row["total_eV"]
            )
        self.assertEqual(
            check["negative_relative_energy"], sum(r["total_eV"] < 0 for r in check["records"])
        )

    def test_saved_projection(self):
        self.check_projection(NATIVE / "results/rich", 0.006)
        self.check_projection(NATIVE.parent / "evidence/planet/large-gpu", 0.01)
        self.check_projection(NATIVE.parent / "evidence/long/parcel", 0.011)

    def test_shrinking_steps(self):
        folder = NATIVE.parent / "evidence/long"
        runs = [folder / name for name in ("coarse", "fine", "quarter")]
        result = compare(runs)
        self.assertEqual(result["atoms"], 1083)
        self.assertEqual(result["duration_fs"], 1000.0)
        coarse, fine = result["comparisons"]
        self.assertLess(coarse["rms_distance_A"], 0.002)
        self.assertLess(fine["rms_distance_A"], coarse["rms_distance_A"])
        for pair in (coarse, fine):
            self.assertGreater(pair["peak_drift_ratio"], 3)
        with self.assertRaises(ValueError):
            compare(runs[::-1])

    def test_larger_samples(self):
        for name, n, steps in (("parcel", 138681, 5000), ("million", 1000000, 100)):
            root = NATIVE.parent / "evidence/long" / name
            record = json.loads((root / "summary.json").read_text())
            self.assertEqual(n, record["atoms"])
            self.assertEqual(record["checked_frames"], steps + 1)
            self.assertEqual(record["force_members"], 8)
            self.assertIsNone(record["outside_guard"])
            self.assertLess(record["max_drift_over_initial_kinetic"], 1.0e-4)
            self.assertGreater(record["cached_pair_evaluations"], 0)
            self.assertEqual(
                record["counts"], apportion(record["mole_fractions"], record["molecules"])
            )
            self.assertEqual(record["duration_fs"], steps * 0.2)
            self.assertEqual(sum(record["element_counts"].values()), n)

    def check_projection(self, folder, tolerance):
        import base64

        summary = json.loads((folder / "summary.json").read_text())
        view = json.loads((folder / "view.json").read_text())
        for key in ("initial_sha256", "final_sha256", "atoms", "molecules", "counts"):
            self.assertEqual(summary[key], view[key])
        self.assertLess(view["max_quantization_A"], tolerance)
        xyz = np.frombuffer(base64.b64decode(view["xyz"]), dtype="<u2").reshape(2, view["atoms"], 3)
        self.assertFalse(np.array_equal(xyz[0], xyz[1]))
        groups = np.frombuffer(base64.b64decode(view["group"]), dtype="<u2")
        self.assertEqual(len(np.unique(groups)), view["molecules"])
        self.assertEqual(view["encounters"], summary["distinct_molecule_pairs_under_2p5_A"])
        self.assertEqual(view["candidates"], summary["persistent_approaches"])
