"""Replay stored data without a Metal device, a quantum engine or the fitted weights."""

import gzip
import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

from encounter_report import QUANTUM, ROOT, obj, quantum, read_track, report, screen, sensitivity
from encounters import PAIRS, availability, draw, fingerprint
from linked import first_ids, linked
from long_time import verify
from metal import MASS, CONV, KB
from native.handoff import gate
from native.replay_contacts import extracted
from native.scatter import Edges, load

CLOCK = Path("evidence/long/hour")


class Incident(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.log = verify(CLOCK)

    def test_indistinguishable(self):
        # 0 pairs for the first second, 1 for the next 2 s and 3 for the last 5 s.
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with gzip.open(folder / "events.csv.gz", "wt") as f:
                f.write("waiting_s,reaction\n1,CH4 => CH3 + H\n2,CH4 => CH3 + H\n")
            w, dt, states = availability(
                folder, dict(initial={"CH3": 1}, final={"CH3": 3}, seconds=8.0), ("CH3", "CH3")
            )
        np.testing.assert_array_equal(w, [0, 2, 15])
        np.testing.assert_array_equal(dt, [1, 2, 5])
        np.testing.assert_array_equal(states, [[1, 1], [2, 2], [3, 3]])

    def test_dark_requires_no_invented_partners(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "dark"
            result = linked(CLOCK.parent / "dark", target, Path("no-weights-needed"))
            for key in PAIRS:
                self.assertEqual(result[key], {"samples": 0, "pair_seconds": 0.0})
                self.assertFalse((target / "incoming" / (key + ".npz")).exists())
                self.assertEqual(
                    obj(target / "incoming" / (key + ".json"))["events_sha256"],
                    obj(ROOT / "dark" / (key + ".json"))["events_sha256"],
                )
            self.assertFalse((target / "screen").exists())
            self.assertEqual(
                obj(target / "results.json"),
                report(target, CLOCK.parent / "dark", available_only=True),
            )

    def test_replay_and_sampling(self):
        for key in PAIRS:
            cfg, state = load(ROOT / "incoming", key)
            meta, d = draw(CLOCK, self.log, key, cfg["trials"], cfg["seed"], cfg["radius_A"])
            self.assertEqual(fingerprint(state), cfg["state_sha256"])
            self.assertEqual(cfg["pair_seconds"], meta["pair_seconds"])
            for field, values in d.items():
                np.testing.assert_allclose(values, state[field], rtol=3e-13, atol=1.0e-12)
            w, dt, states = availability(CLOCK, self.log, PAIRS[key])
            ids = state["interval"]
            self.assertTrue(np.all(w[ids] > 0))
            starts = np.r_[0.0, np.cumsum(dt[:-1])]
            self.assertTrue(np.all(state["time_s"] >= starts[ids]))
            self.assertTrue(np.all(state["time_s"] <= starts[ids] + dt[ids]))
            np.testing.assert_array_equal(state["available"], states[ids])
            self.assertAlmostEqual(np.mean(state["impact_A"] ** 2) / 64, 0.5, delta=0.06)
            self.assertAlmostEqual(
                np.mean(state["energy_eV"]) / (KB * meta["temperature_K"]), 2, delta=0.21
            )
            mass = MASS[state["sp"]]
            i = cfg["first_size"]
            ma, mb = mass[:i].sum(), mass[i:].sum()

            def relative(p):
                return np.average(p[:, i:], axis=1, weights=mass[i:]) - np.average(
                    p[:, :i], axis=1, weights=mass[:i]
                )

            x, v = state["x"], state["v"]
            dr, dv = relative(x), relative(v)
            np.testing.assert_allclose(np.average(x, axis=1, weights=mass), 0.0, atol=3.0e-15)
            np.testing.assert_allclose(np.average(v, axis=1, weights=mass), 0.0, atol=3.0e-17)
            np.testing.assert_allclose(np.linalg.norm(dr, axis=1), 8.0, rtol=1.0e-14)
            np.testing.assert_allclose(
                np.linalg.norm(dr[:, :2], axis=1), state["impact_A"], atol=1.0e-14
            )
            np.testing.assert_allclose(
                (dv**2).sum(axis=1) / (2 * CONV * (1 / ma + 1 / mb)),
                state["energy_eV"],
                atol=1.0e-15,
            )
            self.assertTrue(np.all((dr * dv).sum(axis=1) < 0))
            self.assertGreater(np.linalg.norm(x[:, :i, None] - x[:, None, i:], axis=-1).min(), 5.2)

    def test_geometric_selection(self):
        self.assertEqual(first_ids(np.array([3.0, 1.5, 1.0, 4.0, 8.0])), (1, 3))
        self.assertEqual(first_ids(np.array([3.0])), (None, None))
        frames = np.ones((4, 2, 3, 8, 3))
        frames[:, 0, :, 0, :] = 1.0
        frames[:, 0, :, 4, 0] = 6.0
        frames[2, 0, 1:, 4, 0] = 4.0
        frames[3, 0, 0, 4, 0] = 2.0
        self.assertEqual(gate(frames), (1, 1))
        self.assertIsNone(gate(frames[:2]))
        frames[1:] = 0.0
        self.assertIsNone(gate(frames))

    def test_hysteresis_and_quarantine(self):
        mon = Edges(2, np.array([1, 0]), 1)
        x = np.zeros((2, 2, 3))
        for k, r in enumerate((8.0, 1.4, 1.2, 1.4, 1.45, 1.2, 1.3)):
            x[:, 1, 0] = [r, 0.1 if k == 1 else r]
            mon.inspect(x, k)
        self.assertEqual(mon.stop.tolist(), [-1, 1])
        (event,) = mon.report(0, 0.2, 6)
        self.assertEqual((event["entries"], event["start_fs"], event["duration_fs"]), (2, 0.4, 0.2))
        self.assertFalse(event["active_at_end"])
        self.assertEqual(mon.report(1, 0.2, 6), [])


class Records(unittest.TestCase):
    def test_original_gas(self):
        pairs = obj(ROOT / "parcel.json")
        self.assertGreater(pairs["builds"], 0)
        samples = list(extracted(CLOCK.parent / "parcel", ROOT / "parcel.npz"))
        self.assertEqual(len(samples), 8)
        for (metadata, coordinates), audit in zip(samples, pairs["pairs"], strict=True):
            self.assertEqual({k: audit[k] for k in metadata}, metadata)
            for frame in audit["frames"]:
                np.testing.assert_array_equal(coordinates[frame["step"]], frame["x_A"])
                self.assertLess(frame["uhf"]["max_JK_error_Eh"], 2e-10)
                if frame["step"] == metadata["step"]:
                    self.assertAlmostEqual(frame["r_A"], metadata["minimum_A"])
                    self.assertTrue(np.isfinite(frame["correlated"]["ccsd_W"]))

    def test_vertical_evidence(self):
        for k in PAIRS:
            saved = obj(ROOT / "vertical" / (k + ".json"))
            self.assertEqual(len(saved["frames"]), 8)
            self.assertGreater(saved["builds"], 0)
            for frame in saved["frames"]:
                i, j = frame["atoms"]
                x = np.array(frame["x_A"])
                self.assertAlmostEqual(np.linalg.norm(x[i] - x[j]), frame["distance_A"])
                for state in frame["states"]:
                    if "uhf_failure" in state:
                        self.assertEqual(k, "hydrogen")
                        self.assertEqual(frame["time_fs"], 0)
                        continue
                    self.assertLessEqual(state["uhf"]["max_JK_error_Eh"], 2e-10)
                    self.assertLessEqual(state["uhf"]["refinement_Eh"], 5e-8)
                    if k == "oxygen":
                        for root in state["SA_CASSCF_5_4"]:
                            s = state["twice_spin"] / 2
                            self.assertAlmostEqual(root["S2"], s * (s + 1), places=5)

    def test_finer_step(self):
        for key in ("h", "cc"):
            _, a, _, _, w, _ = read_track(ROOT / "quantum" / (key + "-singlet"))
            _, b, _, _, q, _ = read_track(ROOT / "quantum" / (key + "-half"))
            length = len(b[::2])
            self.assertLessEqual(length, len(a))
            r, s = [np.linalg.norm(p[:, 0] - p[:, 4], axis=1) for p in (a[:length], b[::2])]
            self.assertLess(np.max(np.abs(r - s)), 0.05)
            self.assertLess(np.max(np.abs(w[:length, 0, 4] - q[::2, 0, 4])), 0.02)

    def test_independent_implementations(self):
        workers = obj(ROOT / "workers.json")
        for name, stats in workers["trajectories"].items():
            m = obj(ROOT / "quantum" / name / "summary.json")
            self.assertEqual(m["source"]["state_sha256"], stats["incoming"])
            self.assertEqual(m["trial"], stats["trial"])
            for field, value in stats.items():
                if field.startswith("max_"):
                    self.assertLessEqual(value, 1.0e-8)
        a, b = [read_track(ROOT / "quantum" / name)[-1] for name in ("h-singlet", "h-long")]
        self.assertGreater(len(b), len(a))
        self.assertLess(max(abs(x["r_A"] - y["r_A"]) for x, y in zip(a, b)), 1.0e-5)
        self.assertLess(max(abs(x["W_CH"] - y["W_CH"]) for x, y in zip(a, b)), 1.0e-5)

    def test_integrity_and_spin_controls(self):
        for name in QUANTUM:
            q = quantum(ROOT, name)
            self.assertGreater(q["fs"], 0)
            if name.endswith("-triplet"):
                a = read_track(ROOT / "quantum" / name)
                b = read_track(ROOT / "quantum" / name.replace("triplet", "singlet"))
                for i in (1, 2):
                    np.testing.assert_array_equal(a[i][0], b[i][0])
                self.assertEqual(a[0]["duration_fs"], b[0]["duration_fs"])
                self.assertTrue(a[0]["gpu_builds"] and b[0]["gpu_builds"])
        self.assertEqual(report(ROOT), obj(ROOT / "results.json"))

    def test_coupled_cluster_geometries(self):
        for name in ("h-singlet", "cc-singlet", "direct-singlet", "hydroxyl", "diffuse"):
            cases = obj(
                ROOT / ("diffuse.json" if name == "diffuse" else "check-" + name + ".json")
            )["cases"]
            if name == "diffuse":
                name = "hydroxyl"
            if name == "hydroxyl":
                with np.load(ROOT / "screen/hydroxyl.npz") as p:
                    ids, x, v = list(p["ids"]), p["x"], p["v"]
            else:
                _, x, v, _, w, _ = read_track(ROOT / "quantum" / name)
            for item in cases:
                for row in item["frames"]:
                    t = row["frame"]
                    ix = (t, ids.index(item["trial"])) if name == "hydroxyl" else t
                    digest = hashlib.sha256(np.array([x[ix], v[ix]]).tobytes()).hexdigest()
                    self.assertEqual(row["frame_sha256"], digest)
                    if "failure" in row:
                        self.assertNotIn("ccsd_Eh", row)
                        continue
                    if name == "hydroxyl":
                        first = item["frames"][0]
                        if "failure" in first:
                            self.assertNotIn("ccsd_t_potential_minus_initial_total_eV", row)
                            continue
                        relative = (
                            row["ccsd_Eh"]
                            - first["ccsd_Eh"]
                            + row["triples_Eh"]
                            - first["triples_Eh"]
                        )
                        self.assertAlmostEqual(
                            relative * 27.211386245988 - first["kinetic_eV"],
                            row["ccsd_t_potential_minus_initial_total_eV"],
                            places=10,
                        )
                    else:
                        self.assertEqual(w[t, 0, 4], row["trajectory_W"])

    def test_entrance_energy(self):
        q = obj(ROOT / "separation.json")
        for key, which in (("h", "h-singlet"), ("cc", "cc-singlet"), ("cc", "direct-singlet")):
            row = q["channels"][key]
            m, _, _, _, _, series = read_track(ROOT / "quantum" / which)
            self.assertEqual(m["basis"], q["basis"])
            self.assertLess(abs(row["difference_eV"]), 1.0e-3)
            incoming = "incoming" if which.startswith("direct") else "launch"
            excess = series[0]["total_eV"] - 27.211386245988 * row["separate_Eh"]
            self.assertAlmostEqual(excess, row[incoming + "_excess_eV"], places=7)

    def test_screen_and_regrouping(self):
        data = {key: screen(ROOT, key) for key in PAIRS}
        self.assertEqual(sum(q["trials"] for q in data.values()), 2048)
        self.assertEqual(sum(q["completed"] for q in data.values()), 2045)
        same, finer = sensitivity(ROOT, "mixed.json")
        for entry in same["channels"].values():
            self.assertEqual(entry["lost"] + entry["gained"], [])
        self.assertTrue(any(q["lost"] or q["gained"] for q in finer["channels"].values()))
        self.assertEqual(sensitivity(ROOT, "refined.json")[0]["trials"], 2048)
        coarse = obj(ROOT / "regrouped.json")["runs"][0]
        fine = obj(ROOT / "refined.json")["runs"][0]
        self.assertEqual(coarse["atoms"], 12800)
        self.assertEqual(coarse["networks"], 8)
        self.assertEqual(coarse["dt_fs"], 2 * fine["dt_fs"])
        for label in ("weights_sha256", "device", "sources", "atoms", "networks"):
            self.assertEqual(coarse[label], fine[label])
        for file in ("batching", "precision"):
            b = obj(ROOT / (file + ".json"))
            self.assertEqual(b["source"], obj(ROOT / "incoming/oxygen.json")["state_sha256"])
            self.assertTrue(b["identical_contacts"])
            self.assertLess(b["max_abs_force_delta_eV_A"], 1.0e-4)
        for row in obj(ROOT / "gradient.json")["cases"]:
            self.assertLess(row["max_reused_delta_eV_A"], 1.0e-8)
            self.assertLess(row["finite_difference_eV_A"], 1.0e-4)
