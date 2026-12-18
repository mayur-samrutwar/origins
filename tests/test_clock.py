"""Kinetic clocks, dark controls, recorded events and exact restart boundaries."""

import json
import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from long_time import verify
from origins import jump
from origins.kinetics import Network, local
from origins.planet import Atmosphere, Settings
from time_checks import check

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "evidence/long"
sys.path.append(str(ROOT / "native"))
from restart import load_checkpoint, restore_monitor, save_checkpoint
from run import Monitor, fingerprint


class Clocks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = Network(local(Settings(), 8, 0))
        cls.counts, cls.vol = cls.net.initialize(100.0, 420)

    def test_independent_rates(self):
        n = self.net
        a = check(n.env["temperature_K"], n.env["density_cm3"])
        self.assertEqual(2 * a["thermal_pairs"], n.thermal_count)
        self.assertEqual(n.thermal_count, 1176)
        self.assertEqual(len(n.env["light"]), 88)
        self.assertEqual(len(set(n.eqs)), len(n.eqs))
        self.assertLess(max(a["max_relative_error"]), 1.0e-10)
        m = Atmosphere(Settings())
        rates = m.light_rates()[8, 0]
        np.testing.assert_allclose(
            rates, [n.env["light"][s] for s in m.photo], rtol=1.0e-9, atol=1.0e-30
        )
        self.assertTrue(all(v == 0.0 for v in local(Settings(), 0, 0)["light"].values()))

    def test_no_self_reaction(self):
        n = self.net
        i = n.eqs.index("CH3 + CH3 => C2H6")
        for count in [1, 2, 7]:
            prop = n.propensity(n.populations({"CH3": count}), 1.0)
            self.assertAlmostEqual(prop[i] / n.k[i], count * (count - 1))
        j = n.eqs.index("SO3 + H2O + H2O => H2SO4 + H2O")
        self.assertAlmostEqual(
            n.propensity(n.populations({"H2O": 3, "SO3": 2}), 0.2)[j] / n.k[j], 2 * 3 * 2 / 0.2**2
        )

    def test_full_replay(self):
        r = verify(ARCHIVE / "hour")
        self.assertEqual(r["initial"], self.counts)
        self.assertEqual(r["initial_elements"], r["final_elements"])
        dark = verify(ARCHIVE / "dark")
        self.assertEqual(dark["initial"], self.counts)
        self.assertEqual(dark["event_count"], 0)
        self.assertEqual(dark["final"], self.counts)
        a, dt, i = self.net.integrate(self.counts, self.vol, 3600.0, 421)
        self.assertEqual(r["counts"], a["counts"])
        self.assertGreater(len(i), 0)
        self.assertTrue(np.all(dt > 0.0))
        self.assertLessEqual(math.fsum(dt), 3600.0)
        if jump.LIB.exists():
            b, wt, ids = self.net.integrate(self.counts, self.vol, 3600.0, 421, native=True)
            np.testing.assert_array_equal(i, ids)
            np.testing.assert_allclose(dt, wt, rtol=1.0e-10, atol=0.0)
            self.assertEqual(a, b)

    def test_scale_and_controls(self):
        for label, sample, probability in (
            ("small", "parcel", 2.0835e-5),
            ("million-clock", "million", 1.50236e-4),
        ):
            run = verify(ARCHIVE / label)
            gpu = json.loads((ARCHIVE / sample / "summary.json").read_text())
            self.assertEqual(run["initial"], gpu["counts"])
            self.assertEqual(run["atoms"], gpu["atoms"])
            self.assertEqual(run["initialization"]["gpu_start_sha256"], gpu["initial_sha256"])
            chance = -math.expm1(-run["initial_total_propensity_s_1"] * run["seconds"])
            self.assertAlmostEqual(chance, probability, places=8)
            self.assertEqual(run["event_count"], 0)
        for case in ("sunlit", "dark", "no_local_methane"):
            data = json.loads((ARCHIVE / "ensemble" / (case + ".json")).read_text())
            self.assertEqual(data["seconds"], 3600)
            self.assertEqual([r["seed"] for r in data["runs"]], list(range(420, 484, 2)))
            ethane = [r["C2H6"] for r in data["runs"]]
            self.assertEqual(np.median(ethane), data["stats"]["C2H6"]["median"])
            expected = (71, 83, 99) if case == "sunlit" else (0, 0, 0)
            self.assertEqual((min(ethane), np.median(ethane), max(ethane)), expected)

    def test_wait_distribution_and_cutoff(self):
        # Analytic test of one first-order transition with no further reaction.
        ix = np.array([[0], [-1], [-1]])

        def sample(seed, t, native=False):
            pop = np.array([1, 0])
            return jump.simulate(
                pop, np.array([2.0]), ix, np.zeros_like(ix), np.array([[-1, 1]]), t, seed, native, 1
            )

        for native in [False, True] if jump.LIB.exists() else [False]:
            for seed in range(15):
                wait = -math.log1p(-float(np.random.default_rng(seed).random())) / 2.0
                self.assertEqual(len(sample(seed, wait * 0.999, native)[0]), 0)
                t, ids = sample(seed, wait * 1.001, native)
                self.assertAlmostEqual(t[0], wait)
                self.assertEqual(list(ids), [0])
        with self.assertRaises(ArithmeticError):
            self.net.integrate(self.counts, self.vol, 3600.0, 421, limit=2)

    def test_network_population_and_tamper(self):
        with self.assertRaises(ValueError):
            self.net.populations({"X": 3})
        with self.assertRaises(ValueError):
            self.net.populations({"O": -1})
        with self.assertRaises(ValueError):
            self.net.integrate(self.counts, self.vol * 2, 10, 1)
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "copy"
            shutil.copytree(ARCHIVE / "hour", d)
            file = d / "summary.json"
            r = json.loads(file.read_text())
            r["final"]["H"] += 1
            file.write_text(json.dumps(r))
            with self.assertRaises(ValueError):
                verify(d)


class MonitorRestart(unittest.TestCase):
    def test_published_restart(self):
        folder = ARCHIVE / "parcel"
        run = json.loads((folder / "summary.json").read_text())
        saved, trace, state, x, v, force = load_checkpoint(folder)
        self.assertEqual(saved["step"], run["steps"])
        self.assertEqual(saved["meta"]["initial_sha256"], run["initial_sha256"])
        self.assertEqual(
            fingerprint(state["species"], state["molecule"], x, v), run["final_sha256"]
        )
        self.assertEqual(trace, (folder / "trace.csv").read_bytes())
        mon = Monitor(state["species"], state["molecule"], state["bonds"], run["dt_fs"])
        restore_monitor(mon, saved["monitor"])
        for k, value in mon.report().items():
            self.assertEqual(value, run[k])

    def test_active_crossing(self):
        from metal import CONTACT

        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            sp = np.array([0, 0])
            ids = np.arange(2)
            bonds = np.empty((0, 2), dtype=int)
            x = np.array([[0.0, 0.0, 0.0], [0.7, 0.0, 0.0]])
            v = np.zeros_like(x)
            np.savez(folder / "initial.npz", species=sp, molecule=ids, bonds=bonds, x=x, v=v)
            meta = dict(atoms=2, initial_sha256=fingerprint(sp, ids, x, v), planned_steps=200)
            (folder / "trace.csv").write_text("saved\n")
            pairs = np.array([(0, 1, 0.7)], dtype=CONTACT)
            mon = Monitor(sp, ids, bonds, 0.25)
            for step in range(101):
                mon.inspect(pairs, x, 21.0, step)
            save_checkpoint(folder, meta, mon, 100, {}, x, v, v)
            (folder / "trace.csv").write_text("saved\npartial write")
            rec, trace, _, *_ = load_checkpoint(folder)
            self.assertEqual(trace, b"saved\n")
            other = Monitor(sp, ids, bonds, 0.25)
            restore_monitor(other, rec["monitor"])
            for step in range(101, 201):
                for m in (mon, other):
                    m.inspect(pairs, x, 21.0, step)
            self.assertEqual(mon.report(), other.report())
            self.assertEqual(other.report()["persistent_approaches"], 1)
            (folder / "trace.csv").write_text("changed\n")
            with self.assertRaises(ValueError):
                load_checkpoint(folder)
