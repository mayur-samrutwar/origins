"""Compare unwrapped positions at the same physical time across timestep refinements."""

import argparse
import json
from pathlib import Path

import numpy as np

from restart import state_hash


def compare(folders):
    if len(folders) < 2:
        raise ValueError("Give at least two runs, starting with the largest timestep")
    keys = ("initial_sha256", "weights_sha256", "box_A", "duration_fs", "force_members", "device")
    rows = []
    previous = None
    for folder in folders:
        row = json.loads((folder / "summary.json").read_text())
        if (
            row["outside_guard"] is not None
            or row["checked_frames"] != row["steps"] + 1
            or row["steps"] != row["planned_steps"]
            or row["duration_fs"] != row["steps"] * row["dt_fs"]
        ):
            raise ValueError("Incomplete run")
        with np.load(folder / "initial.npz", allow_pickle=False) as a:
            sp, ids = a["species"], a["molecule"]
            if state_hash(sp, ids, a["x"], a["v"]) != row["initial_sha256"]:
                raise ValueError("Initial state mismatch")
        with np.load(folder / "end.npz", allow_pickle=False) as a:
            x = a["x"]
            if state_hash(sp, ids, x, a["v"]) != row["final_sha256"]:
                raise ValueError("Endpoint mismatch")
        if previous is not None:
            if any(previous[key] != row[key] for key in keys) or previous["dt_fs"] <= row["dt_fs"]:
                raise ValueError("Use the same starting state and physical time with decreasing dt")
            distance = np.linalg.norm(x - last, axis=1)
            rows.append(
                dict(
                    coarse_fs=previous["dt_fs"],
                    fine_fs=row["dt_fs"],
                    rms_distance_A=float(np.sqrt(np.mean(distance**2))),
                    maximum_distance_A=float(distance.max()),
                    peak_drift_ratio=previous["maximum_abs_energy_drift_eV_atom"]
                    / row["maximum_abs_energy_drift_eV_atom"],
                )
            )
        previous, last = row, x
    return dict(atoms=row["atoms"], duration_fs=row["duration_fs"], comparisons=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path, nargs="+")
    print(json.dumps(compare(p.parse_args().runs), indent=2, allow_nan=False))
