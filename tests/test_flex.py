"""Stage 3 checks. No live electronic-structure solver or Metal device required."""

import hashlib
import json
import math
import unittest
from pathlib import Path

import numpy as np
from scipy.constants import Boltzmann, atomic_mass
from scipy.spatial.transform import Rotation

import flex_compare as scoring
from flex_check import electronic
from flex_controls import ballistic
from flex_dynamics import MODES, TEMPS, Engine, coefficients, digest, launch
from flex_electronic import interaction
from flex_fit import from_lines, model, predict
from flex_paths import assess
from flex_speed import by_duration, dispatch
from flex_structure import KB, MASS, ROOT, features, read, spectrum
from flex_triple import compare as triple_comparison

NATIVE = any((Path("build") / ("flex." + s)).exists() for s in ("so", "dylib"))


class Flexible(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.potential = read(ROOT / "potential.json")
        cls.mol = read()
        cls.points = from_lines(ROOT / "test.jsonl")
        cls.draw, cls.info = launch(298, 2048)

    def test_thermal_flux(self):
        data = self.info
        self.assertAlmostEqual(data["mean_b_squared"], 32, delta=1.6)
        self.assertAlmostEqual(data["mean_translation_eV"] / (KB * 298), 2, delta=0.12)
        self.assertGreater(data["acceptance"], 0.4)
        q = self.draw["flex"].reshape(-1, 2, 2, 4, 3)
        rigid = self.draw["rigid"].reshape(q.shape)
        com = np.einsum("i,ntkij->ntkj", MASS, q) / MASS.sum()
        np.testing.assert_allclose(com, rigid[:, :, :, 0], atol=1e-13)
        np.testing.assert_allclose(com.sum(axis=2), 0, atol=1e-13)
        distances = np.linalg.norm(com[:, 0, 1] - com[:, 0, 0], axis=1)
        np.testing.assert_allclose(distances, 8, atol=1e-13)
        internal = features(q[:, 0], self.mol["r0_A"])
        self.assertGreater(float(np.mean(internal[..., 4])), 1.0e-3)
        self.assertGreater(float(np.mean(internal[..., 0])), 1.0e-4)

    def test_six_modes(self):
        freqs = spectrum(np.array(self.mol["hessian_eV_A2"]))
        self.assertEqual(len(freqs), 6)
        np.testing.assert_allclose(freqs, self.mol["local_frequencies_cm"], atol=0.003)
        fine = read(ROOT / "modes_half.json")
        np.testing.assert_allclose(freqs, spectrum(np.array(fine["hessian_eV_A2"])), atol=0.01)
        self.assertLess(self.mol["umbrella_max_abs_eV"], 0.002)

    def test_translation_rotation_exchange(self):
        xyz = np.stack([a["xyz_A"] for a in self.points])
        rotation = Rotation.from_rotvec([-0.7, 0.2, 2.0]).as_matrix()
        for key in ("small", "large"):
            co = model(self.potential, key)
            values = predict(xyz, co)
            for idx in ([4, 5, 6, 7, 0, 1, 2, 3], [0, 2, 1, 3, 4, 7, 5, 6]):
                np.testing.assert_allclose(
                    predict(xyz[:, idx] @ rotation + 3.5, co), values, atol=1e-12
                )
            far = xyz.copy()
            far[:, 4:, 2] += 9
            np.testing.assert_array_equal(predict(far, co), np.zeros(len(xyz)))

    def test_electronic_inputs(self):
        train = from_lines(ROOT / "train.jsonl")
        self.assertEqual(len(train), 384)
        self.assertEqual(len(self.points), 84)
        self.assertEqual(sum(r["role"] == "flex" for r in train), 256)
        train_hashes = {digest(np.asarray(r["xyz_A"])) for r in train}
        for r in self.points:
            self.assertNotIn(digest(np.asarray(r["xyz_A"])), train_hashes)
        for r in train + self.points + from_lines(ROOT / "reference.jsonl"):
            self.assertAlmostEqual(interaction(r), r["interaction_eV"], places=10)
            self.assertAlmostEqual(r["pair"]["spin2"], 0.0, places=6)
            self.assertAlmostEqual(r["A"]["spin2"], 0.75, places=6)
            self.assertAlmostEqual(r["B"]["spin2"], 0.75, places=6)

    def test_stated_gate(self):
        checks = read(ROOT / "checks.json")
        x = np.stack([d["xyz_A"] for d in self.points if d["role"] == "test"])
        y = (
            np.array([interaction(d) for d in self.points if d["role"] == "test"])
            - self.potential["far_eV"]
        )
        mask = abs(y) < 0.2
        rms = np.sqrt(np.mean((predict(x, model(self.potential))[mask] - y[mask]) ** 2))
        self.assertAlmostEqual(rms, checks["below_200_meV"]["rms_eV"], places=10)
        self.assertEqual(int(mask.sum()), checks["below_200_meV"]["n"])
        ok = rms < 0.005 and checks["radial_rms_eV_A"] < 0.05
        self.assertEqual(bool(ok), checks["quantitative_gate"])
        self.assertFalse(checks["quantitative_gate"])

    def test_area_factor_and_bounds(self):
        speed = 4 * math.sqrt(Boltzmann * 298 / (math.pi * atomic_mass * MASS.sum()))
        self.assertAlmostEqual(
            scoring.full_rate(298) * 1e11, math.pi * 64e-16 * speed * 100 * 1.0e11 / 8
        )
        trial = np.zeros((4, 8))
        trial[:, 0] = [2.59, 2.83, 3.4, 2.8]
        trial[:, 2] = [2, 1, 0, -1]
        a = scoring.score(trial, 1)
        self.assertEqual(a["k"], 0.25)
        self.assertEqual(a["if_all_unresolved_cross"], 0.75)
        self.assertEqual(scoring.score(trial, 1, 2.9)["hits"], 2)
        with self.assertRaises(ValueError):
            scoring.validate(trial, 4, 100)

    def test_speed_replay(self):
        for record in read(ROOT / "speed.json"):
            with np.load(
                ROOT / "metal" / f"{record['T_K']}-large_flex.npz", allow_pickle=False
            ) as f:
                self.assertEqual(digest(f["values"]), record["outputs_sha256"])
        a, b = self.draw["flex"], self.draw["rigid"]
        np.testing.assert_array_equal(by_duration(a, True), by_duration(b, False))

        class Identity:
            def run(self, x, *args):
                return x[:, :8], 0.0

        np.testing.assert_array_equal(dispatch(Identity(), a, None, True)[0], a[:, :8])

    def test_primary_and_replication(self):
        sha = hashlib.sha256((ROOT / "potential.json").read_bytes()).hexdigest()
        for name, folder in (("results", "metal"), ("replication", "repeat")):
            report = read(ROOT / (name + ".json"))
            self.assertEqual(sha, report["potential_sha256"])
            self.assertEqual(len(report["groups"]), len(MODES) * len(TEMPS))
            for row in report["groups"]:
                T, m = row["T_K"], row["model"]
                path = ROOT / folder / f"{T}-{m}.npz"
                with np.load(path, allow_pickle=False) as data:
                    meta = json.loads(str(data["meta"]))
                    y = data["values"]
                self.assertEqual(sha, meta["potential_sha256"])
                self.assertEqual(y.shape[0], row["n"])
                val = scoring.score(y, scoring.full_rate(T))
                self.assertEqual(row["primary"]["hits"], val["hits"])
                self.assertAlmostEqual(row["primary"]["k"] * 1e11, val["k"] * 1e11, places=10)
                self.assertEqual(row["guard"], int((y[:, 2] == -1).sum()))
                self.assertLess(val["upper95_with_unresolved"], row["fit"])
                if folder == "metal":
                    with np.load(ROOT / "half" / path.name, allow_pickle=False) as more:
                        alt = json.loads(str(more["meta"]))
                        self.assertEqual(alt["inputs_sha256"], meta["inputs_sha256"])
                        self.assertEqual(alt["step_fs"], meta["step_fs"] / 2)
                        self.assertEqual(
                            row["half"]["hits"], int((more["values"][:, 2] == 2).sum())
                        )

    def test_path_checks(self):
        rows = from_lines(ROOT / "paths.jsonl")
        path_report = assess(rows, self.potential)
        self.assertEqual(len(path_report["rows"]), 16)
        self.assertAlmostEqual(
            read(ROOT / "paths.json")["radial_rms_eV_A"], path_report["radial_rms_eV_A"], places=9
        )
        high = from_lines(ROOT / "triple.jsonl")
        self.assertEqual(len(high), 8)
        lookup = {r["id"]: r for r in rows}
        for d in high:
            self.assertEqual(d["xyz_A"], lookup[d["id"][3:]]["xyz_A"])
        self.assertEqual(triple_comparison(high), read(ROOT / "triple.json"))

    @unittest.skipUnless(NATIVE, "build with sh native/build_flex.sh")
    def test_native_gradient(self):
        result = electronic(self.potential)
        self.assertLess(result["numerics"]["gradient_eV_A"], 1.0e-6)
        self.assertLess(result["numerics"]["torque_eV"], 1.0e-10)
        self.assertAlmostEqual(
            result["radial_rms_eV_A"], read(ROOT / "checks.json")["radial_rms_eV_A"], places=10
        )

    @unittest.skipUnless(NATIVE, "build with sh native/build_flex.sh")
    def test_native_integrators(self):
        e = Engine()
        p = coefficients(self.potential, "large_rigid")
        self.assertEqual(ballistic(self.draw["rigid"][:64], p, e)["disagreements"], 0)
        p = coefficients(self.potential, "large_flex", duration=10)
        x = self.draw["flex"][:1]
        track, one = e.trace(x[0], p, stride=1)
        many, _ = e.run(x, p, True)
        np.testing.assert_allclose(one, many[0], atol=1e-10)
        self.assertEqual(len(track), 40)
        self.assertGreater(float(np.ptp(np.linalg.norm(track[:, 1] - track[:, 0], axis=1))), 1.0e-4)
        self.assertLess(one[3], 0.004)
