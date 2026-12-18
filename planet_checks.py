"""Compare independent transfer implementations and refine the atmospheric grid."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from statistics import median

import numpy as np

from origins.planet import Atmosphere, Settings


def baseline(summary):
    return {
        name: summary[name]
        for name in ("primary_dissociations", "max_relative_photon_residual", "elapsed_s")
    } | {"CO": summary["final"]["CO"], "OH": summary["final"]["OH"], "O1D": summary["final"]["O1D"]}


def difference(report, ref):
    return {
        name: (report[name] - ref[name]) / ref[name]
        for name in ("primary_dissociations", "CO", "OH", "O1D")
    }


def compute(threads):
    settings = Settings()
    reference = Atmosphere(settings)
    fast = Atmosphere(settings, threads)
    left, right = reference.light_rates(), fast.light_rates()
    fractions = np.abs(left - right).sum(axis=(0, 1)) / np.maximum(
        1.0e-40, np.abs(left).sum(axis=(0, 1))
    )
    err = float(fractions.max())
    if err > 1.0e-8 or float(abs(left - right).max()) > 1.0e-10:
        raise ArithmeticError(f"Native rate mismatch {err}")
    # ABBA, repeated twice. Includes per-cell balance checks and history, excludes I/O.
    timing = {"numpy": [], "native": []}
    diff = []
    for implementation in [reference, fast, fast, reference] * 2:
        implementation.reset()
        result = implementation.run().report()
        key = "native" if implementation.threads else "numpy"
        timing[key].append(result["elapsed_s"])
        print(key, result["elapsed_s"], flush=True)
        if implementation is reference:
            ref = result
        else:
            if ref["initial"] != result["initial"] or ref["final_atoms"] != result["final_atoms"]:
                raise ArithmeticError("Atom allocation differs")
            diff.append(
                max(
                    abs(a - b) / max(1, a)
                    for a, b in zip(ref["channels"].values(), result["channels"].values())
                )
            )
    if max(diff) > 1.0e-7:
        raise ArithmeticError("Channel extent mismatch")
    speedup = median(timing["numpy"]) / median(timing["native"])
    tests = []
    original = baseline(ref)
    for params in [
        dict(angles=4),
        dict(angles=16),
        dict(steps=8),
        dict(bin_nm=0.05),
        dict(profile="no_ozone"),
    ]:
        case = replace(settings, **params)
        r = baseline(Atmosphere(case, threads).run().report())
        delta = difference(r, original)
        tests.append(dict(change=params, run=r, relative_to_reference=delta))
        print(params, delta, flush=True)
    return dict(
        threads=threads,
        summary=original,
        elapsed_s=timing,
        speedup=speedup,
        max_rate_absolute_s_1=float(abs(left - right).max()),
        max_channel_relative_L1_rates=err,
        maximum_relative_channel_total_error=max(diff),
        comparisons=tests,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--threads", type=int, default=6)
    args = p.parse_args()
    if args.threads < 1:
        p.error("Run the native backend with 1 or more threads")
    args.output.write_text(json.dumps(compute(args.threads), indent=2, allow_nan=False) + "\n")
