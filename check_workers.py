"""Check serial and concurrent singlet/triplet calculations on identical input pairs."""

import argparse
import time
from pathlib import Path

import numpy as np

from encounter_report import read_track
from linked import trajectories
from long_time import write


def check(source, work):
    from native.quantum import dynamic

    work.mkdir(parents=True, exist_ok=False)
    incoming = source / "incoming"
    tasks = [
        ("direct-singlet", 53, 0, 6.0, 0.2, True, None, True),
        ("direct-triplet", 53, 2, 6.0, 0.2, True, None, True),
        ("h-singlet", 17, 0, 6.0, 0.2, True, None, False),
        ("h-triplet", 17, 2, 6.0, 0.2, True, None, False),
    ]
    # Load the GPU implementation and libraries once in the main process.
    dynamic(incoming, work / "warmup", 17, 0, 0.2, 0.2, "6-31g*", True)
    results = {"duration_fs": 6.0, "step_fs": 0.2, "elapsed_s": {}, "trajectories": {}}
    for jobs in (1, 2):
        start = time.perf_counter()
        trajectories(incoming, work / str(jobs), jobs, tasks)
        results["elapsed_s"][str(jobs)] = time.perf_counter() - start
    for name, *_ in tasks:
        runs = [read_track(work / str(n) / name) for n in (1, 2)]
        if runs[0][0]["source"] != runs[1][0]["source"]:
            raise ValueError("Inputs changed")
        delta = [float(abs(runs[0][j] - runs[1][j]).max()) for j in range(1, 5)]
        totals = np.array([[v["total_eV"] for v in r[-1]] for r in runs])
        if (
            not np.isfinite(delta).all()
            or max(delta) > 1.0e-8
            or not np.allclose(totals[0], totals[1], rtol=0, atol=1.0e-9)
        ):
            raise ArithmeticError("Trajectory changed")
        for r in runs:
            if r[0]["gpu_builds"] != 2 * len(r[-1]) or r[0]["max_JK_error_Eh"] > 2e-10:
                raise ArithmeticError("Invalid GPU verification")
        results["trajectories"][name] = dict(
            device=runs[0][0]["device"],
            trial=runs[0][0]["trial"],
            incoming=runs[0][0]["source"]["state_sha256"],
            max_position_delta_A=delta[0],
            max_velocity_delta_A_fs=delta[1],
            max_force_delta_eV_A=delta[2],
            max_index_delta=delta[3],
            max_energy_delta_eV=float(abs(totals[1] - totals[0]).max()),
        )
    results["speedup"] = results["elapsed_s"]["1"] / results["elapsed_s"]["2"]
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "work", "out"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    write(a.out, check(a.source, a.work))
