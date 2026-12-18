"""Check methyl Hessian resolution, free-particle dynamics and thermal sampling."""

import argparse
import json
from pathlib import Path

import numpy as np

from flex_dynamics import DT, TMAX, Engine, coefficients, launch
from flex_structure import KB, ROOT, features, force_constants, read, spectrum, thermal


def finer_modes():
    mol = read()
    step = mol["step_A"] / 2
    h, asym = force_constants(np.array(mol["xyz_A"]), step)
    freq = spectrum(h)
    return {
        "step_A": step,
        "asymmetry_eV_A2": asym,
        "hessian_eV_A2": h.tolist(),
        "frequencies_cm": freq.tolist(),
        "max_change_cm": float(np.max(np.abs(freq - mol["frequencies_cm"]))),
    }


def ballistic(x, p, engine, metal=False):
    # All intermolecular coefficients set to zero. Rigid carbon centers move
    # linearly. Evaluate the exact closest approach on the same time grid.
    params = p.copy()
    params[12:] = 0
    r = x[:, 12:15] - x[:, :3]
    v = x[:, 36:39] - x[:, 24:27]
    t = -np.sum(r * v, axis=1) / np.sum(v * v, axis=1)
    grid = np.clip(np.rint(t / DT) * DT, 0, TMAX)
    exact = np.linalg.norm(r + v * grid[:, None], axis=1) <= 2.60
    y, _ = engine.run(x, params, False, metal, batch=8192)
    return {
        "n": len(x),
        "device": engine.device,
        "expected": int(exact.sum()),
        "counted": int((y[:, 2] == 2).sum()),
        "disagreements": int((exact != (y[:, 2] == 2)).sum()),
        "timeouts": int((y[:, 2] == 0).sum()),
        "max_drift_eV": float(y[:, 3].max()),
    }


def thermal_check(t, n=8192):
    mol = read()
    results = []
    for it in (48, 192):
        # Independent random draws for the two chain lengths.
        x, a = thermal(mol, t, n, np.random.default_rng(482900 + it), it)
        f = features(x, mol["r0_A"])
        e = (f @ mol["elastic"]) / (t * KB)
        results.append(
            {
                "T_K": t,
                "n": n,
                "iterations": it,
                "mean_potential_kT": float(e.mean()),
                "se_kT": float(e.std(ddof=1) / np.sqrt(len(e))),
                "rms_height_A": float(np.sqrt(2 * f[:, 4].mean())),
                "rms_stretch_A": float(np.sqrt(2 * f[:, 0].mean() / 3)),
                "acceptance": a,
            }
        )
    return results


def controls(metal):
    x, _ = launch(298)
    p = coefficients(read(ROOT / "potential.json"), "small_rigid")
    return {
        "free": ballistic(x["rigid"], p, Engine(), metal),
        "thermal": thermal_check(298) + thermal_check(714),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--modes", action="store_true")
    group.add_argument("--metal", action="store_true")
    a = parser.parse_args()
    data = finer_modes() if a.modes else controls(a.metal)
    with a.out.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
    print(data.get("max_change_cm", data))
