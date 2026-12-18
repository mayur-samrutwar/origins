"""Exploratory follow-up. Allow a cooled complex to reactivate for 1 µs.

Run after scoring. No observation is used by the propagator. This does not
revise the registered first-passage observable, its score, or its model inputs.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy import linalg

from ethane_audit import LOCK, locked
from ethane_model import HCM, KB, collision, molecules, phase_space


def propagate(P, overflow, threshold, flux, kd, Z, seconds, steps):
    """Backward equation for being below threshold at a fixed age.

    Retain every level, including the ground state. Within the energy grid
    only dissociation removes a molecule. Exiting the upper edge is tracked
    separately. Each implicit step averages over an exponential duration.
    The total duration has the requested mean with relative spread 1/sqrt(N).
    """
    delta = seconds / steps
    s = delta * Z
    A = np.array(P, order="F", copy=True)
    A *= -s
    ix = np.diag_indices(len(A))
    A[ix] += 1.0 + s + delta * kd
    lu, piv = linalg.lu_factor(A, overwrite_a=True, check_finite=False)
    x = np.zeros((len(A), 3), order="F")
    x[:threshold, 0] = 1.0
    x[threshold:, 1] = 1.0
    for _ in range(steps):
        x[:, 2] += s * overflow
        x = linalg.lu_solve((lu, piv), x, overwrite_b=True, check_finite=False)
    if x.min() < -1.0e-8 or x.sum(axis=1).max() > 1.0 + 1.0e-8 or not np.isfinite(x).all():
        raise ArithmeticError("Probability check failed")
    return flux @ x[threshold:]


def at_temperature(species, cases, T, step, counts, age):
    tau = KB * T / HCM / step
    n = math.ceil(40 * tau) + 1
    rest, g, threshold, flux, diss, high = phase_space(species, T, step, n, "ccsd_t_Eh")
    P, down, overflow, rowerr, _ = collision(rest, g, 0, len(g), tau)
    if np.max(np.abs(down)) > 1.0e-10:
        raise ArithmeticError("Below-ground transition")
    kd = np.r_[np.zeros(threshold), diss]
    result = {}
    for case in cases:
        if case["T_K"] != T:
            continue
        values = []
        for count in counts:
            cooled, excited, leak = propagate(
                P, overflow, threshold, flux, kd, case["frequency"], age, count
            )
            values.append(
                {
                    "steps": count,
                    "conditional": float(cooled),
                    "energized": float(excited),
                    "overflow": float(leak),
                    "rate": float(high * 1.0e6 * cooled),
                }
            )
        result[case["id"]] = {"levels": len(g), "row_error": rowerr, "solutions": values}
    return result


def run():
    age = 1.0e-6
    cases = [p for p in locked()["predictions"] if p["tier"] == "primary"]
    species = molecules()
    fine = {}
    coarse = {}
    for t in sorted({c["T_K"] for c in cases}):
        for store, step, counts in ((coarse, 20.0, [64]), (fine, 10.0, [16, 64])):
            store.update(at_temperature(species, cases, t, step, counts, age))
            print(t, step, "complete", flush=True)
    results = []
    for case in cases:
        key = case["id"]
        short, long = fine[key]["solutions"]
        rough = coarse[key]["solutions"][-1]
        if long["conditional"] > case["conditional"] + 1.0e-7:
            raise ArithmeticError("Being below threshold exceeds first passage")
        results.append(
            {
                "id": key,
                "T_K": case["T_K"],
                "torr": case["pressure"],
                "gas": case["gas"],
                "locked_first_passage": case["rate"],
                "at_age": long["rate"],
                "retained_fraction": long["rate"] / case["rate"],
                "relative_time_check": short["rate"] / long["rate"] - 1.0,
                "relative_grid_check": rough["rate"] / long["rate"] - 1.0,
            }
        )
    return {
        "lock": LOCK,
        "timing": "post-score diagnostic only",
        "age_s": age,
        "units": "cm^3 molecule^-1 s^-1 per initial radical pair density",
        "max_time_difference": max(abs(r["relative_time_check"]) for r in results),
        "max_grid_difference": max(abs(r["relative_grid_check"]) for r in results),
        "results": results,
        "grid_10_cm": fine,
        "grid_20_cm": coarse,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    data = run()
    with args.out.open("x") as fh:
        json.dump(data, fh, indent=2, allow_nan=False)
        fh.write("\n")
    print(data["max_time_difference"], data["max_grid_difference"])
