"""Compare rotational cooling with the statistical one-collision kernel."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.constants import electron_volt

from ethane_model import HCM, Model, capture, molecules
from helium_dynamics import COLUMNS, SEED, STEP, area_rate, draw
from helium_points import ROOT
from helium_run import GRAINS, RUNS, SIZE, TEMPS, digest, path


def read(root, run, t, j, hash_value):
    with np.load(path(root, run, t, j), allow_pickle=False) as f:
        meta = json.loads(str(f["meta"]))
        y = f["values"]
    if (
        meta["input_sha256"] != hash_value
        or meta["T_K"] != t
        or meta["grain"] != j
        or meta["dt_fs"] != RUNS[run][0]
        or meta["backend"] != run
        or meta["seed"] != SEED
        or meta["n"] != SIZE
        or tuple(meta["columns"]) != COLUMNS
        or y.shape != (SIZE, 6)
        or not np.isfinite(y).all()
        or not np.isin(y[:, 5], [-1.0, 0.0, 1.0]).all()
    ):
        raise ValueError("Unmatched trajectory input or output")
    return meta, y


def wilson(k, n, z=1.959963984540054):
    f = k / n
    scale = 1.0 + z * z / n
    middle = (f + 0.5 * z * z / n) / scale
    half = z * math.sqrt(f * (1.0 - f) / n + z * z / (4 * n * n)) / scale
    return max(0.0, middle - half), min(1.0, middle + half)


def series(root, model, t, j):
    threshold = (j + 0.5) * STEP * HCM / electron_volt
    area = area_rate(t)
    input_hash = digest(draw(t, j, SIZE))
    runs = {name: read(root, name, t, j, input_hash) for name in RUNS}
    ref = runs["reference"][1]
    valid = ref[:, 5] == 1.0
    success = valid & (ref[:, 0] < -threshold)
    count = int(success.sum())
    unresolved = int(SIZE - valid.sum())
    slow = int((ref[:, 5] == 0.0).sum())
    lo, hi = wilson(count, SIZE)[0], wilson(count + unresolved, SIZE)[1]
    stat = 1.0e6 * capture(model.m["C2H6"], model.m["He"], t) * model.down[j]
    rigid = area * count / SIZE
    p = {
        "T_K": t,
        "grain": j,
        "excess_meV": threshold * 1.0e3,
        "n": SIZE,
        "completed": int(valid.sum()),
        "timed_out": slow,
        "inside_grid_floor": unresolved - slow,
        "crossings": count,
        "statistical": float(stat),
        "rotor_lower": rigid,
        "rotor_upper": area * (count + unresolved) / SIZE,
        "ratio": float(rigid / stat),
        "wilson_low": area * lo,
        "wilson_high": area * hi,
        "heating_above_excess": int((valid & (ref[:, 0] > threshold)).sum()),
    }
    metrics = {}
    for name, (meta, y) in runs.items():
        done = y[:, 5] == 1.0
        both = done & valid
        crossed = done & (y[:, 0] < -threshold)
        delta = abs(y[both, 0] - ref[both, 0])
        metrics[name] = {
            "device": meta["device"],
            "elapsed_s": meta["elapsed_s"],
            "gpu_s": meta["gpu_s"],
            "n_steps": int(y[:, 4].sum()),
            "peak_drift_eV": float(abs(y[done, 1]).max()),
            "peak_angular_drift": float(abs(y[done, 2]).max()),
            "closest_A": float(y[:, 3].min()),
            "status_differences": int((y[:, 5] != ref[:, 5]).sum()),
            "count": int(crossed.sum()),
            "classification_differences": int((crossed != success).sum()),
            "max_delta_change_eV": float(delta.max()),
            "median_delta_change_eV": float(np.median(delta)),
        }
    return p, metrics


def score(root):
    observations = []
    audit = {}
    for t in TEMPS:
        model = Model(molecules(), t)
        for j in GRAINS:
            p, a = series(root, model, t, j)
            observations.append(p)
            audit[f"{t}-{j}"] = a
    summary = {}
    for name in RUNS:
        items = [v[name] for v in audit.values()]
        summary[name] = {"device": items[0]["device"]}
        for k in (
            "elapsed_s",
            "gpu_s",
            "n_steps",
            "status_differences",
            "count",
            "classification_differences",
        ):
            summary[name][k] = sum(s[k] for s in items)
        for k in ("peak_drift_eV", "peak_angular_drift", "max_delta_change_eV"):
            summary[name][k] = max(s[k] for s in items)
        summary[name]["closest_A"] = min(s["closest_A"] for s in items)
    return observations, {
        "runs": summary,
        "units": "cm^3 molecule^-1 s^-1",
        "n": sum(p["n"] for p in observations),
        "unfinished": sum(p["n"] - p["completed"] for p in observations),
        "crossings": sum(p["crossings"] for p in observations),
        "outside_sampling_intervals": sum(
            not p["wilson_low"] <= p["statistical"] <= p["wilson_high"] for p in observations
        ),
        "per_case": audit,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--data", type=Path, default=ROOT)
    args = parser.parse_args()
    points, report = score(args.data)
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "transfer.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(points[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(points)
    with (args.out / "transfer.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(
        report["n"],
        "trajectories",
        report["crossings"],
        "crossed",
        report["unfinished"],
        "unresolved",
    )
