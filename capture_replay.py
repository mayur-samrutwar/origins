"""Re-evaluate independent pairs and check the shared-integral optimization."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from capture_rates import record_energy
from capture_surface import BASIS, file_for, point, samples, task
from ethane_model import EH, HCM


def replay(raw):
    # One warm-up excluded from the measurements.
    probe = list(samples())
    point(task(*probe[1], 3.35, BASIS))
    results = []
    for i, r in enumerate((3.1, 3.35, 3.6)):
        job = task(*probe[32 * i], r, BASIS)
        energies = {}
        timing = {}
        for reuse in (False, True) if i % 2 == 0 else (True, False):
            t = perf_counter()
            p = point(job, reuse=reuse)
            method = "shared" if reuse else "separate"
            timing[method] = perf_counter() - t
            energies[method] = record_energy(p) * EH / HCM
        strict = point(job, reuse=False, strict=True)
        energies["strict"] = record_energy(strict) * EH / HCM
        archived = json.loads(file_for(raw, job).read_text())
        energies["archive"] = record_energy(archived) * EH / HCM
        results.append({"job": job, "uncentered_cm": energies, "seconds": timing})
    max_delta = max(
        abs(a["uncentered_cm"]["archive"] - v) for a in results for v in a["uncentered_cm"].values()
    )
    if max_delta > 0.02:
        raise ArithmeticError("Investigate inconsistent repeated energies")
    return {
        "max_delta_cm": max_delta,
        "median_timing_ratio": median(a["seconds"]["separate"] for a in results)
        / median(a["seconds"]["shared"] for a in results),
        "cases": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    data = replay(args.raw)
    with args.out.open("x") as fh:
        json.dump(data, fh, indent=2, allow_nan=False)
        fh.write("\n")
    print(data["max_delta_cm"], data["median_timing_ratio"])
