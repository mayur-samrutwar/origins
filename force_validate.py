"""Score frozen models against electronic force projections. No kinetic data here."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from flex_check import electronic, unit_checks
from flex_dynamics import Engine, coefficients
from flex_electronic import interaction, point
from flex_fit import from_lines, model
from flex_structure import ROOT as OLD
from flex_structure import read
from force_fit import MODELS, fields, load_set
from force_quantum import jobs, observables, subset
from force_samples import FAMILIES, ROOT, STEP

COLS = ("energy_eV", "radial_eV_A", "other_eV_A")


def frozen():
    data = read(ROOT / "models.json")
    for filename, expected in data["sha256"].items():
        if hashlib.sha256(Path(filename).read_bytes()).hexdigest() != expected:
            raise ValueError("Training archive mismatch")
    if data["models"]["stage3"]["large"] != read(OLD / "potential.json")["large"]:
        raise ValueError("Stage 3 reference changed")
    return {k: {**data["models"][k], "far_eV": data["far_eV"]} for k in MODELS}


def measure(rows, learned):
    """Evaluate the interaction alone. Intramolecular forces cancel in the targets."""
    params = coefficients(learned, "large_flex")
    engine = Engine()
    values = []
    for g in rows:
        energy, grad = engine.field(np.array(g["xyz_A"]), params, flex=False)
        values.append([energy, -np.sum(grad * g["radial"]), -np.sum(grad * g["other"])])
    return np.array(values)


def stats(residual):
    return {
        "n": len(residual),
        "rms": float(np.sqrt(np.mean(residual**2))),
        "bias": float(residual.mean()),
        "mae": float(np.mean(abs(residual))),
        "max": float(np.max(abs(residual))),
    }


def summarize(rows, actual, est):
    delta = est - actual

    def group(mask):
        return {key: stats(delta[mask, j]) for j, key in enumerate(COLS)}

    key = abs(actual[:, 0]) < 0.2
    overall = group(np.ones(len(rows), dtype=bool))
    weak = stats(delta[key, 0])
    checks = [
        weak["rms"] < 0.005,
        overall["radial_eV_A"]["rms"] < 0.05,
        overall["other_eV_A"]["rms"] < 0.05,
    ]
    return {
        "all": overall,
        "below_200_meV": weak,
        "pass_all": all(checks),
        "passes": dict(zip(COLS, checks, strict=True)),
        "by_stratum": {
            str(s): group(np.array([r["stratum"] == s for r in rows])) for s in range(6)
        },
        "by_projection": {k: stats(delta[[r["kind"] == k for r in rows], 2]) for k in FAMILIES},
    }


def main():
    models = frozen()
    rows, actual = load_set("test")
    seen = {(r["seed"], r["index"]) for r in subset("train")}
    if any((r["seed"], r["index"]) in seen for r in rows):
        raise ValueError("Trajectory leaked across splits")
    estimates = {}
    summary = {}
    for name, learned in models.items():
        est = measure(rows, learned)
        estimates[name] = est
        report = summarize(rows, actual, est)
        error = float(np.max(abs(fields(rows) @ model(learned) - est)))
        if error > 1.0e-6:
            raise ArithmeticError("Projection does not match energy derivatives")
        report["max_field_error"] = error
        report["numerical_checks"] = unit_checks(rows, learned)
        prior = electronic(learned)
        report["earlier_reserved"] = {
            k: prior[k] for k in ("all", "below_200_meV", "radial_rms_eV_A")
        }
        print(
            name,
            report["below_200_meV"]["rms"],
            report["all"]["radial_eV_A"]["rms"],
            report["all"]["other_eV_A"]["rms"],
            report["pass_all"],
        )
        summary[name] = report
    samples = [
        {
            "id": r["id"],
            "kind": r["kind"],
            "cc_A": r["cc_A"],
            "quantum": actual[i].tolist(),
            **{name: est[i].tolist() for name, est in estimates.items()},
        }
        for i, r in enumerate(rows)
    ]
    return {
        "models_sha256": hashlib.sha256((ROOT / "models.json").read_bytes()).hexdigest(),
        "columns": COLS,
        "summary": summary,
        "rows": samples,
    }


def displacement():
    rows, y = load_set("train")
    training = {r["id"]: v for r, v in zip(rows, y, strict=True)}
    subset_rows, finer = load_set("fine")
    delta = finer - np.array([training[r["id"]] for r in subset_rows])
    if np.max(abs(delta[:, 0])) > 1e-10:
        raise ArithmeticError("Changed center")
    return {
        "step_A": STEP,
        "fine_step_A": STEP / 2,
        "radial_eV_A": stats(delta[:, 1]),
        "other_eV_A": stats(delta[:, 2]),
    }


def storage():
    """Two complete training stencils with independent integral storage."""
    rows = subset("train")
    data = from_lines(ROOT / "train.jsonl")
    pairs = []
    for index in (0, 15):
        original = data[index]["points"]
        if any("integral_storage" in p for p in original):
            raise ValueError("Expected original disk-backed energies")
        rerun = [point(j, incore=True) for j in jobs(rows[index], False)]
        diff = observables(rerun, STEP) - observables(original, STEP)
        pairs.append(
            {
                "id": rows[index]["id"],
                "change": diff.tolist(),
                "max_delta_eV": max(
                    abs(interaction(a) - interaction(b))
                    for a, b in zip(original, rerun, strict=True)
                ),
                "repeat": rerun,
            }
        )
    return {"columns": COLS, "rows": pairs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--fine", action="store_true")
    group.add_argument("--storage", action="store_true")
    a = parser.parse_args()
    report = displacement() if a.fine else storage() if a.storage else main()
    with a.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
