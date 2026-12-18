"""Numerical controls for the locked association forecast. No observations."""

import argparse
import json
import platform
import statistics
import time
from hashlib import sha256
from pathlib import Path

import numpy as np
import scipy
from scipy.constants import torr

from ethane_forecast import ROOT, fingerprints, predict
from ethane_model import Model, depth_cm, molecules

LOCK = "360db8d9a82beed40c7258990537320bf3d3755af29818252a86444eb15a5984"
COMMIT = "f61687ba016950eb6f16ccd11356d3c2d4d14cdb"


def locked():
    raw = (ROOT / "forecast.json").read_bytes()
    if sha256(raw).hexdigest() != LOCK:
        raise ValueError("Prediction file changed after lock")
    data = json.loads(raw)
    if data["inputs"] != fingerprints():
        raise ValueError("Inputs or predictor changed after lock")
    return data


def sensitivity(cases, species, **options):
    results, checks = predict(cases, species, fast=False, **options)
    change = {
        new["id"]: new["rate"] / old["rate"] - 1 for old, new in zip(cases, results, strict=True)
    }
    return {
        "relative_changes": change,
        "max_abs_relative": max(map(abs, change.values())),
        "max_row_error": max(x["row_error"] for x in checks.values()),
        "well_cm": next(iter(checks.values()))["well_cm"],
    }


def repeat_pressure_sweep():
    # Charge kernel construction to BOTH approaches, and diagonalization to
    # the fast approach on each repetition. No precomputed prediction cache.
    T = 305.0
    gas = "He"
    p = torr * np.geomspace(0.6, 600, 64)
    species = molecules()
    elapsed = [[], []]
    errors = []
    for run in range(3):
        by_mode = {}
        for fast in (False, True) if run % 2 == 0 else (True, False):
            start = time.perf_counter()
            model = Model(species, T)
            vals = np.array([model.rate(x, gas, fast=fast)["rate"] for x in p])
            elapsed[fast].append(time.perf_counter() - start)
            by_mode[fast] = vals
            del model
        errors.append(float(abs(by_mode[True] / by_mode[False] - 1.0).max()))
    direct, fast = map(statistics.median, elapsed)
    return {
        "T_K": T,
        "gas": gas,
        "n": len(p),
        "min_torr": p.min() / torr,
        "max_torr": p.max() / torr,
        "direct_s": elapsed[0],
        "spectral_s": elapsed[1],
        "median_speedup": direct / fast,
        "max_abs_relative": max(errors),
        "architecture": platform.machine(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }


def passes(audit):
    return (
        audit["lock"] == LOCK
        and audit["grid_5"]["max_abs_relative"] < 0.05
        and audit["cutoff_48"]["max_abs_relative"] < 0.05
        and audit["sweep"]["max_abs_relative"] < 1.0e-6
        and audit["forecast_direct_check"] < 1.0e-6
    )


def audit():
    base = locked()
    cases = [x for x in base["predictions"] if x["tier"] == "primary"]
    species = molecules()
    check = {
        "lock": LOCK,
        "commit": COMMIT,
        "well_cm": depth_cm(species),
        "forecast_direct_check": max(
            x["direct_check_max_relative"] or 0 for x in base["temperatures"].values()
        ),
        "forecast_max_row_error": max(x["row_error"] for x in base["temperatures"].values()),
        "forecast_max_overflow": max(abs(x["tail_bound"]) for x in base["predictions"]),
    }
    for key, kw in (
        ("grid_5", {"step": 5.0}),
        ("cutoff_48", {"cut": 48.0}),
        ("grid_20", {"step": 20.0}),
        ("ccsd", {"method": "ccsd_Eh"}),
        ("mp2", {"method": "mp2_Eh"}),
    ):
        check[key] = sensitivity(cases, species, **kw)
        print(key, check[key]["max_abs_relative"], flush=True)
    fine = species.copy()
    for name in ("CH3", "C2H6"):
        fine[name] = json.loads((ROOT / "fine_modes" / (name + ".json")).read_text())
        if fine[name]["hessian_step_A"] != 0.001:
            raise ValueError("Incorrect displacement")
    check["half_displacement"] = sensitivity(cases, fine)
    check["half_displacement"]["max_frequency_change_cm"] = max(
        float(
            np.max(
                np.abs(np.subtract(fine[name]["frequencies_cm"], species[name]["frequencies_cm"]))
            )
        )
        for name in ("CH3", "C2H6")
    )
    check["sweep"] = repeat_pressure_sweep()
    check["numerical_pass"] = passes(check)
    return check


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    result = audit()
    with args.out.open("x") as fh:
        json.dump(result, fh, indent=2, allow_nan=False)
        fh.write("\n")
    print(
        "numerical checks", result["numerical_pass"], "speedup", result["sweep"]["median_speedup"]
    )
