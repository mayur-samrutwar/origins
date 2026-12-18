"""Validate the published gas measurements without GPU hardware."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from bath import CONV, MASS, R, fingerprint, flatten, prepare
from bath_benchmark import benchmark
from bath_electronic import cases
from bath_report import ROOT, kinetic, read, report
from bath_score import export, rows, score


class GasBath(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta, cls.start, cls.end, cls.steps, cls.history = read(ROOT / "primary")

    def test_original_incident_states_and_temperature(self):
        meta, states = prepare()
        s = self.start
        for k in ("sources", "gas_sha256", "side_A", "modes_sha256", "density_A3"):
            self.assertEqual(meta[k], self.meta[k])
        self.assertAlmostEqual(self.meta["side_A"] ** 3 * self.meta["density_A3"], 8.0)
        self.assertAlmostEqual(sum(meta["probabilities"]), 1.0)
        self.assertEqual(len(states), 514)
        if self.meta["numpy"] == np.__version__:
            # Different BLAS builds may change the last few bits of rotations.
            generated = flatten(states)
            for key in generated:
                np.testing.assert_allclose(generated[key], s[key], atol=1e-12, rtol=0)
        for i in range(2, len(states)):
            a = s["offset"][i]
            b = s["offset"][s["channel"][i]]
            n = s["size"][i]
            for name in ("x", "v", "sp"):
                np.testing.assert_array_equal(s[name][a : a + n], s[name][b : b + n])

    def test_minimum_distances_and_vacuum(self):
        self.assertTrue(np.all(self.history[0, :, 1] >= 2.7))
        self.assertTrue(np.all(self.history[:, :2, 1] == R))
        self.assertTrue(np.all(self.end["first"][:2] < 0))
        self.assertTrue(np.all(np.isnan(self.history[:, :, 2]) == (self.history[:, :, 1] < R)))

    def test_internal_energy_invariant_under_boost(self):
        s = self.start
        k, t = kinetic(s, s["v"])
        boost = np.array([0.02, -0.02, 0.03])
        kp, tp = kinetic(s, s["v"] + boost)
        np.testing.assert_allclose(k, kp, atol=1e-12, rtol=0)
        for i in range(2):
            mass = MASS[s["sp"][s["group"] == i]].sum()
            self.assertAlmostEqual(t[i], 0.0)
            self.assertAlmostEqual(tp[i], mass * boost.dot(boost) / (2 * CONV))

    def test_audit_and_integration(self):
        m, _s, e, steps, series = read(ROOT / "half")
        self.assertEqual(m["dt_fs"] * 2, self.meta["dt_fs"])
        self.assertEqual(m["steps"], self.meta["steps"] * 2)
        self.assertEqual(m["weights_sha256"], self.meta["weights_sha256"])
        self.assertEqual(m["input_sha256"], fingerprint(self.start))
        self.assertEqual(steps[-1], self.steps[-1] * 2)
        self.assertEqual(len(series), len(self.history))
        check = json.loads((ROOT / "checks.json").read_text())
        for name in ("max_cache_difference", "max_reuse_difference"):
            self.assertLessEqual(max(check[name]), 1e-10)
        for key in ("single", "batch"):
            energy, force = check["max_double_difference_eV_eV_A"][key]
            self.assertLess(energy, 5e-4)
            self.assertLess(force, 0.002)
        self.assertLess(e["peak_drift_eV"].max(), self.end["peak_drift_eV"].max())

    def test_static_selection(self):
        for name in ("primary", "half"):
            saved = json.loads((ROOT / name / "electronic.json").read_text())
            selected = cases(ROOT / name)
            self.assertGreater(len(selected), 0)
            self.assertEqual(len(saved), len(selected))
            for case, r in zip(selected, saved):
                for k in case:
                    self.assertEqual(case[k], r[k])
                self.assertTrue(r["counterpoise"])
                for p in [r, r["smaller_basis"]]:
                    e = np.asarray(p["hartree_hf_mp2"])[:, 1]
                    self.assertAlmostEqual(p["mp2_eV"], (e[0] - e[1] - e[2]) * 27.211386245988)
                self.assertAlmostEqual(np.mean(r["ani_members_eV"]), r["ani_mean_eV"])
                cc = np.array(r["coupled_cluster"]["hartree_ccsd_ccsd_t"])[:, 1]
                self.assertAlmostEqual(
                    r["coupled_cluster"]["ccsd_t_eV"], (cc[0] - cc[1] - cc[2]) * 27.211386245988
                )

    def test_radial_gradients(self):
        for r, force in [*rows(), *rows(ROOT / "half")]:
            g = np.array(force["gradients_to_force_eV_A"])
            n = r["first_size"]
            net = (g[0] - g[1] - g[2])[n:].sum(axis=0)
            axis = np.array(force["outward_unit_vector"])
            self.assertAlmostEqual(np.linalg.norm(axis), 1.0)
            self.assertAlmostEqual(net @ axis, force["mp2_radial_eV_A"])
            fd = (force["minus_eV"] - force["plus_eV"]) / (2 * force["check_step_A"])
            self.assertAlmostEqual(fd, force["central_force_eV_A"])
            self.assertLess(abs(net @ axis - fd), 1.0e-5)

    def test_reusable_diagnostics(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            export(folder)
            model = folder / "ani.csv"
            for name in ("ani.csv", "frozen.xyz"):
                self.assertEqual((folder / name).read_text(), (ROOT / "primary" / name).read_text())
            error = score(model)
            self.assertEqual(error["n"], 5)
            self.assertAlmostEqual(error["mae_vs_ccsd_t_eV"], 0.11148337)
            lines = model.read_text().splitlines()
            for broken in [lines[:-1], lines + lines[-1:], lines[:-1] + ["209,nan,0"]]:
                model.write_text("\n".join(broken))
                with self.assertRaises(ValueError):
                    score(model)

    def test_momentum_and_replay_guards(self):
        for name in ("primary", "half"):
            _, s, e, _, _ = read(ROOT / name)
            change = MASS[s["sp"], None] * (e["final_v"] - s["v"])
            net = np.array([np.bincount(s["group"], weights=a) for a in change.T])
            self.assertLess(abs(net).max(), 1e-10)
            free = e["first"] < 0
            self.assertTrue(np.all(e["where"][free] == -1))
            self.assertTrue(np.all(e["closest_A"][free] == R))
            # Fully isolated replicas must follow the contemporaneous vacuum solution.
            for i in np.flatnonzero(free):
                a = s["offset"][i]
                b = s["offset"][s["channel"][i]]
                n = s["size"][i]
                for k in ("final_v", "final_x"):
                    np.testing.assert_array_equal(e[k][a : a + n], e[k][b : b + n])

    def test_published_report(self):
        published = json.loads((ROOT / "results.json").read_text())
        new = report()
        self.assertEqual(new["replication"], published["replication"])
        self.assertEqual(new["replication"]["shared_exposures"], 45)
        self.assertEqual(len(new["paired_losses"]), 10)
        self.assertEqual(new["replication"]["same_sign"], 8)
        self.assertEqual(len(benchmark()["points"]), 5)
        self.assertAlmostEqual(benchmark()["points"][0]["ratio"], 2.335, places=3)
        for name in ("primary", "half"):
            rows = new[name]["exposures"]
            self.assertLess(new[name]["max_direct_difference_eV"], 1.0e-5)
            self.assertEqual(new[name]["static_errors"], published[name]["static_errors"])
            self.assertEqual(
                sum(c["flagged_for_review"] for c in new[name]["channels"].values()), 0
            )
            self.assertEqual(len(rows), sum(c["in_range"] for c in new[name]["channels"].values()))
            self.assertEqual(
                [r["id"] for r in rows], [r["id"] for r in published[name]["exposures"]]
            )
            for item in rows:
                self.assertEqual(item["bracketed"], "loss_vs_vacuum_eV" in item)
                self.assertEqual(item["detached_end"], item["end_excess_eV"] is not None)
            for c, ch in new[name]["channels"].items():
                self.assertEqual(ch, published[name]["channels"][c])

    def test_viewer_values(self):
        from encounter_view import bath_view

        view = bath_view(ROOT)
        for name, n, max_error_id in [("primary", 10, 321), ("half", 11, 209)]:
            v = view[name]
            self.assertEqual(len(v["loss"]), n)
            self.assertEqual(v["flags"], 0)
            self.assertEqual(v["total"], 512)
            self.assertEqual(len(v["energies"]), 5)
            self.assertEqual(
                max(v["energies"], key=lambda row: abs(row[4] - row[6]))[0], max_error_id
            )
