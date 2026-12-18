"""Electronic tests and finite-difference checks, independent of the rates."""

import argparse
import json
from pathlib import Path

import numpy as np

from capture_rates import load, potential
from capture_surface import BASIS as SMALL
from capture_surface import LARGE
from ethane_model import HCM
from flex_dynamics import Engine, coefficients
from flex_electronic import STEP, interaction
from flex_fit import error, from_lines, model, predict
from flex_structure import ROOT, electron_volt, features, read


def unit_checks(rows, learned):
    # Central differences in all 24 nuclear coordinates, independent code paths.
    x = np.stack([row["xyz_A"] for row in rows])
    coef = model(learned)
    e = Engine()
    p = coefficients(learned, "large_flex")
    mol = read()

    def evaluate(q):
        internal = features(q.reshape(-1, 4, 3), mol["r0_A"]) @ np.array(mol["elastic"])
        return predict(q, coef) + internal.reshape(-1, 2).sum(axis=1)

    err = np.zeros(4)
    h = 1.0e-5
    D = np.eye(24).reshape(24, 8, 3) * h
    for q in x:
        v, grad = e.field(q, p)
        fd = (evaluate(q + D) - evaluate(q - D)) / (2 * h)
        err = np.maximum(
            err,
            [
                abs(v - evaluate(q[None])[0]),
                abs(grad.ravel() - fd).max(),
                abs(grad.sum(axis=0)).max(),
                abs(np.cross(q, grad).sum(axis=0)).max(),
            ],
        )
    if max(err) > 1.0e-5:
        raise ArithmeticError(f"Native force mismatch {err}")
    return dict(
        zip(
            ["energy_eV", "gradient_eV_A", "translation_eV_A", "torque_eV"],
            err.tolist(),
            strict=True,
        )
    )


def electronic(learned):
    rows = from_lines(ROOT / "test.jsonl")
    data = {d["id"]: d for d in rows}
    test = [r for r in rows if r["role"] == "test"]
    if len(test) != 64 or len(data) != 84:
        raise ValueError("Test incomplete")
    x = np.stack([d["xyz_A"] for d in test])
    true = np.array([interaction(d) - learned["far_eV"] for d in test])
    y = predict(x, model(learned))
    mask = abs(true) < 0.2
    stats = error(y[mask], true[mask])
    e = Engine()
    p = coefficients(learned, "large_flex")
    checks = []
    for j, (obs, val) in enumerate(zip(true, y, strict=True)):
        r = {"id": test[j]["id"], "observed_eV": obs, "predicted_eV": val}
        if j < 10:
            up = data[f"force-{j:03d}-+1"]
            dn = data[f"force-{j:03d}--1"]
            ref = (interaction(up) - interaction(dn)) / (2 * STEP)
            _, grad = e.field(x[j], p, flex=False)
            r.update(radial_ref_eV_A=ref, radial_eV_A=float(grad[4:, 2].sum()))
        checks.append(r)
    residual = np.array([q["radial_ref_eV_A"] - q["radial_eV_A"] for q in checks[:10]])
    radial_rms = float(np.sqrt(np.mean(residual**2)))
    return {
        "all": error(y, true),
        "below_200_meV": stats,
        "radial_rms_eV_A": radial_rms,
        "quantitative_gate": stats["rms_eV"] < 0.005 and radial_rms < 0.05,
        "numerics": unit_checks(test, learned),
        "checks": checks,
    }


def basis_checks():
    data = {r["id"]: r for r in from_lines(ROOT / "reference.jsonl")}
    old = load()
    out = []
    for s in (3.1, 3.6):
        for tag in ("face", "edge", "cross"):
            d = {"configuration": tag, "radius_A": s}
            for short, b in (("cc_pvdz", SMALL), ("aug_cc_pvdz_direct", LARGE)):
                d[short] = potential(old, (b, s, tag)) * HCM / electron_volt
            for z in ("dz", "tz"):
                d["aug_cc_pv" + z] = interaction(data[f"{z}-{tag}-{s:.2f}"]) - interaction(
                    data[z + "-far"]
                )
            out.append(d)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--basis", action="store_true")
    a = parser.parse_args()
    result = basis_checks() if a.basis else electronic(read(ROOT / "potential.json"))
    with a.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(result if a.basis else {k: v for k, v in result.items() if k != "checks"})
