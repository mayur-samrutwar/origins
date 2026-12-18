"""Test a fixed Stage 5 model against independent electronic labels and derivatives."""

import argparse
from pathlib import Path

import numpy as np

from flex_electronic import interaction
from flex_fit import from_lines, model
from flex_structure import ROOT as OLD
from flex_structure import features, planar, read
from force_validate import frozen, stats
from pivot_fit import PREVIOUS, ROOT, correction, load_model, pair_energy, save, sha
from pivot_quantum import monomers, pairs
from pivot_run import Pivot, params


def checked(kind, role):
    cases = (pairs if kind == "pairs" else monomers)(role)
    rows = from_lines(ROOT / f"{kind}_{role}.jsonl")
    for case, row in zip(cases, rows, strict=True):
        if (
            row["role"] != case["role"]
            or row["id"] != case["id"]
            or not np.allclose(case["xyz_A"], row["xyz_A"], rtol=0, atol=1e-10)
        ):
            raise ValueError("Unexpected geometry")
        if kind == "pairs" and (
            abs(interaction(row) - row["interaction_eV"]) > 1e-10 or row["basis"] != case["basis"]
        ):
            raise ValueError("Invalid electronic labels")
    return rows


def ri_controls():
    old = {r["id"]: r for r in from_lines(OLD / "reference.jsonl")}
    return {
        r["id"]: interaction(r) - interaction(old[r["id"]]) for r in checked("pairs", "reference")
    }


def pair_comparison(engine, rows, p, far):
    by_id = {r["id"]: r for r in rows}
    cases = []
    for r in rows:
        key = r["id"]
        if key.count("-") != 2:
            continue
        x = np.array(r["xyz_A"])
        e, g = engine.field(x, p, False)
        sep = x[4] - x[0]
        radius = np.linalg.norm(sep)
        value = interaction(r) - far
        case = {
            "id": key,
            "R_A": radius,
            "target_eV": value,
            "prediction_eV": e,
            "error_eV": e - value,
        }
        if key + "-+1" in by_id:
            force = (interaction(by_id[key + "--1"]) - interaction(by_id[key + "-+1"])) / 0.01
            pred = -np.sum(g[4:] @ (sep / radius))
            case.update(target_eV_A=force, prediction_eV_A=pred, error_eV_A=pred - force)
        cases.append(case)

    def group(rows, k="error_eV"):
        return stats(np.array([r[k] for r in rows]))

    return {
        "all_eV": group(cases),
        "weak_eV": group([r for r in cases if abs(r["target_eV"]) < 0.2]),
        "outer_eV": group([r for r in cases if r["R_A"] >= 4.6 - 1.0e-8]),
        "radial_eV_A": group([r for r in cases if "error_eV_A" in r], "error_eV_A"),
        "cases": cases,
    }


def internal_comparison(engine, rows, p):
    far = planar(p[0]) + np.array([0.0, 0.0, 20.0])
    data = []
    for r in rows:
        e, g = engine.field(np.vstack((r["xyz_A"], far)), p)
        data.append([e - r["ump2_energy_eV"], *(-g[:4] - r["ump2_force_eV_A"]).ravel()])
    y = np.array(data)
    return {"energy_eV": stats(y[:, 0]), "force_eV_A": stats(y[:, 1:].ravel())}


def derivatives(engine, fitted):
    base = model(frozen()["forces"])
    p = params(fitted)
    mol = read()
    local = correction(fitted)
    cases = from_lines(PREVIOUS / "train_geometry.jsonl")
    distances = [2.60, 2.83, 3.10, 3.48, 4.6, 4.83, 5.38, 5.8, 6.3, 8.0, 8.8, 10.0, 11.0]
    h = 1e-5
    dx = h * np.eye(24).reshape(24, 8, 3)
    rows = []
    for i, r in enumerate(distances):
        x = np.array(cases[5 * i]["xyz_A"])
        x[4:] += x[0] - x[4] + np.array([0, 0, r])

        def total(z):
            a = z.reshape(-1, 2, 4, 3)
            intra = features(a, p[0]) @ mol["elastic"] + local(a)
            return pair_energy(z, fitted, base) + np.sum(intra, axis=1)

        e, g = engine.field(x, p)
        num = (total(x + dx) - total(x - dx)) / (2 * h)
        rows.append(
            {
                "R_A": r,
                "energy_eV": abs(e - total(x[None])[0]),
                "gradient_eV_A": np.max(abs(g.ravel() - num)),
                "net_force_eV_A": np.max(abs(g.sum(axis=0))),
                "net_torque_eV": np.max(abs(np.cross(x, g).sum(axis=0))),
            }
        )
    return {k: max(r[k] for r in rows) for k in rows[0] if k != "R_A"}


def validate():
    engine = Pivot()
    fitted = load_model()
    ri = ri_controls()
    references = checked("pairs", "test")
    local = checked("monomers", "test")
    audit = read(PREVIOUS / "internal.json")["records"]
    deriv = derivatives(engine, fitted)
    models = {}
    for mode in ("stage4", "combined"):
        p = params(fitted, mode)
        sub = {
            "all": local,
            "thermal": [r for r in local if r["T_K"] is not None],
            "bend": [r for r in local if r["T_K"] is None],
            "launch": [r for r in audit if r["sample"] == "launch"],
            "peak": [r for r in audit if r["sample"] == "peak"],
        }
        models[mode] = {
            "pair": pair_comparison(engine, references, p, fitted["far_eV"]),
            "internal": {name: internal_comparison(engine, s, p) for name, s in sub.items()},
        }
    old, new = models["stage4"], models["combined"]

    def rms(record):
        return record["rms"]

    checks = {
        "ri": max(map(abs, ri.values())) < 0.0005,
        "weak": rms(new["pair"]["weak_eV"]) < 0.005,
        "radial": rms(new["pair"]["radial_eV_A"]) < 0.05,
        "outer": rms(new["pair"]["outer_eV"]) < rms(old["pair"]["outer_eV"]),
        "vibrations": rms(new["internal"]["all"]["force_eV_A"])
        < rms(old["internal"]["all"]["force_eV_A"]),
    }
    return {
        "model_sha256": sha(ROOT / "model.json"),
        "checks": checks,
        "passes": all(checks.values()),
        "numerical": deriv,
        "ri_minus_conventional_eV": ri,
        "models": models,
        "monomer_gradient_max_eV_A": max(
            abs(r["error_eV_A"]) for r in read(ROOT / "gradient.json")
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    results = validate()
    print(results["checks"], results["numerical"])
    save(args.out, results)
