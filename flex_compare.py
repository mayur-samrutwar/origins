"""Score all three frozen entrance models. No rate data enter the integrator."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.constants import Boltzmann, atomic_mass

from flex_dynamics import (
    COLUMNS,
    DT,
    MODES,
    RADIUS,
    SEED,
    TEMPS,
    TMAX,
    N,
    digest,
    launch,
)
from flex_replay import LONG_FS, PREFIX
from flex_structure import MASS, ROOT, read
from helium_compare import wilson


def full_rate(T):
    """Event coefficient for unit passage probability, in cm^3 molecule^-1 s^-1."""
    speed = math.sqrt(8 * Boltzmann * T / (math.pi * 0.5 * MASS.sum() * atomic_mass))
    return math.pi * (RADIUS * 1e-10) ** 2 * speed * 1.0e6 * 0.25 * 0.5


def validate(y, n, steps):
    if (
        y.shape != (n, len(COLUMNS))
        or not np.isfinite(y).all()
        or not np.isin(y[:, 2], [-1, 0, 1, 2]).all()
        or np.any(y[:, 1] < 1)
        or np.any(y[:, 1] > steps)
        or np.any(y[y[:, 2] == 0, 1] != steps)
        or np.any(y[y[:, 2] == 2, 0] > 2.600001)
        or np.any(y[y[:, 2] == 1, 0] < 2.599999)
        or np.any(y[:, 3] < y[:, 4])
        or np.any(y[:, 3] < 0)
    ):
        raise ValueError("Inconsistent trajectory data")


def load_group(folder, key, dt, inputs, potential_sha, n=N, seed=SEED):
    with np.load(folder / (key + ".npz"), allow_pickle=False) as f:
        meta = json.loads(str(f["meta"]))
        y = f["values"]
    expect = {
        "model": key.split("-")[1],
        "T_K": int(key.split("-")[0]),
        "n": n,
        "seed": seed,
        "columns": list(COLUMNS),
        "step_fs": dt,
        "stop_fs": TMAX,
        "potential_sha256": potential_sha,
        "inputs_sha256": inputs,
    }
    if any(meta[k] != v for k, v in expect.items()):
        raise ValueError("Launch or model mismatch " + key)
    validate(y, n, int(TMAX / dt))
    return meta, y


def score(y, rate, radius=2.60):
    feasible = y[:, 2] != -1
    mask = y[:, 2] == 2 if radius == 2.60 else feasible & (y[:, 0] <= radius)
    k = int(mask.sum())
    missing = int(((y[:, 2] <= 0) & ~mask).sum())
    n = len(y)
    low, high = wilson(k, n)
    return {
        "hits": k,
        "unresolved": missing,
        "k": rate * k / n,
        "if_all_unresolved_cross": rate * (k + missing) / n,
        "wilson95": [rate * low, rate * high],
        "upper95_with_unresolved": rate * wilson(k + missing, n)[1],
    }


def differences(a, b, rate):
    # All trajectories retain their prespecified weights. An unfinished draw
    # contributes zero to the finite-window count, with bounds given separately.
    delta = (b[:, 2] == 2).astype(float) - (a[:, 2] == 2)
    k = float(rate * delta.mean())
    margin = float(1.959964 * rate * delta.std(ddof=1) / math.sqrt(len(a)))
    return {
        "status_changes": int((b[:, 2] != a[:, 2]).sum()),
        "new": int((delta > 0).sum()),
        "lost": int((delta < 0).sum()),
        "delta_k": k,
        "paired95": [k - margin, k + margin],
    }


def deviation(y):
    q = np.percentile(y[:, 3], [50, 99, 100])
    return {
        "median_eV": q[0],
        "p99_eV": q[1],
        "max_eV": q[2],
        "max_end_eV": float(y[:, 4].max()),
        "median_max_height_A": float(np.median(y[:, 6])),
        "median_max_stretch_A": float(np.median(y[:, 7])),
    }


def endpoint(hits, ref, *, radius=RADIUS):
    k = np.array([full_rate(t) * h.mean() for t, h in zip(TEMPS, hits, strict=True)])
    k *= (radius / RADIUS) ** 2
    den = math.log(TEMPS[-1] / TEMPS[0])
    exponent = math.log(k[-1] / k[0]) / den
    # Same scaled random numbers across T. Use paired influence values.
    a, b = hits[0], hits[-1]
    spread = 1.959964 * (b / b.mean() - a / a.mean()).std(ddof=1) / (den * math.sqrt(len(a)))
    return {
        "endpoint_exponent": exponent,
        "paired95": [exponent - spread, exponent + spread],
        "mean_fold_error": float(np.exp(np.mean(np.abs(np.log(k / ref))))),
    }


def compare(folder):
    old = read(Path("evidence/capture/refined.json"))["reference_fit"]
    ref = {r["T_K"]: r["fit"] for r in old}
    sha = hashlib.sha256((ROOT / "potential.json").read_bytes()).hexdigest()
    groups, paired = [], []
    hits = {m: [] for m in MODES}
    with np.load(folder / "cpu.npz", allow_pickle=False) as cpu:
        for t in TEMPS:
            launch_values, _ = launch(t)
            hashes = {k: digest(a) for k, a in launch_values.items()}
            rate = full_rate(t)
            samples = {}
            for m in MODES:
                key = f"{t}-{m}"
                inputs = hashes[m.split("_")[1]]
                info, y = load_group(folder / "metal", key, DT, inputs, sha)
                info2, half = load_group(folder / "half", key, DT / 2, inputs, sha)
                samples[m] = y
                hits[m].append(y[:, 2] == 2)
                primary = score(y, rate)
                prefix, ids, long = cpu[key], cpu[key + "-index"], cpu[key + "-long"]
                validate(prefix, PREFIX, int(TMAX / DT))
                validate(long, len(ids), int(LONG_FS / (DT / 2)))
                if not np.array_equal(ids, np.flatnonzero(y[:, 2] == 0)):
                    raise ValueError("Timeout replay mismatch")
                followed = y.copy()
                followed[ids] = long
                groups.append(
                    {
                        "T_K": t,
                        "model": m,
                        "n": N,
                        "device": info["device"],
                        "elapsed_s": info["elapsed_s"],
                        "kernel_s": info["gpu_s"],
                        "half_elapsed_s": info2["elapsed_s"],
                        "half_kernel_s": info2["gpu_s"],
                        "steps": int(y[:, 1].sum()),
                        "half_steps": int(half[:, 1].sum()),
                        "guard": int((y[:, 2] == -1).sum()),
                        "half_guard": int((half[:, 2] == -1).sum()),
                        "primary": primary,
                        "fit": ref[t],
                        "ratio": primary["k"] / ref[t],
                        "outer": {f"{r:.2f}": score(y, rate, r) for r in (2.75, 2.90)},
                        "drift": deviation(y),
                        "half_drift": deviation(half),
                        "half": score(half, rate),
                        "half_step_change": differences(y, half, rate),
                        "prefix_n": PREFIX,
                        "cpu_change": differences(y[:PREFIX], prefix, rate),
                        "followed": score(followed, rate),
                        "extended_n": len(ids),
                        "extended_passes": int((long[:, 2] == 2).sum()),
                        "extended_guard": int((long[:, 2] == -1).sum()),
                    }
                )
            paired.append(
                {
                    "T_K": t,
                    "basis": differences(samples[MODES[0]], samples[MODES[1]], rate),
                    "flexibility": differences(samples[MODES[1]], samples[MODES[2]], rate),
                }
            )
    summary = {m: endpoint(hits[m], np.array([ref[t] for t in TEMPS])) for m in MODES}
    return {
        "units": "cm^3 molecule^-1 s^-1",
        "observable": "first inward passage to 2.60 A in 4 ps",
        "potential_sha256": sha,
        "fits_lab_rates": False,
        "electronic_checks_passed": read(ROOT / "checks.json")["quantitative_gate"],
        "summary": summary,
        "paired": paired,
        "groups": groups,
    }


def replicate(folder):
    """Post-score Monte Carlo replication on the unchanged electronic models."""
    n, seed = 32768, 981452
    sha = hashlib.sha256((ROOT / "potential.json").read_bytes()).hexdigest()
    ref = {r["T_K"]: r["fit"] for r in read(Path("evidence/capture/refined.json"))["reference_fit"]}
    groups, paired = [], []
    hits = {m: [] for m in MODES}
    for t in TEMPS:
        x, _ = launch(t, n, seed)
        rate = full_rate(t)
        samples = {}
        for m in MODES:
            meta, y = load_group(
                folder / "repeat", f"{t}-{m}", DT / 2, digest(x[m.split("_")[1]]), sha, n, seed
            )
            samples[m] = y
            hits[m].append(y[:, 2] == 2)
            primary = score(y, rate)
            groups.append(
                {
                    "T_K": t,
                    "model": m,
                    "device": meta["device"],
                    "n": n,
                    "elapsed_s": meta["elapsed_s"],
                    "steps": int(y[:, 1].sum()),
                    "guard": int((y[:, 2] == -1).sum()),
                    "primary": primary,
                    "fit": ref[t],
                    "ratio": primary["k"] / ref[t],
                    "outer": {f"{r:.2f}": score(y, rate, r) for r in (2.75, 2.90)},
                    "drift": deviation(y),
                }
            )
        paired.append(
            {
                "T_K": t,
                "basis": differences(samples[MODES[0]], samples[MODES[1]], rate),
                "flexibility": differences(samples[MODES[1]], samples[MODES[2]], rate),
            }
        )
    summary = {m: endpoint(hits[m], np.array([ref[t] for t in TEMPS])) for m in MODES}
    return {
        "units": "cm^3 molecule^-1 s^-1",
        "seed": seed,
        "step_fs": DT / 2,
        "potential_sha256": sha,
        "summary": summary,
        "paired": paired,
        "groups": groups,
    }


def save(report, out):
    out.mkdir(parents=True, exist_ok=True)
    with (out / "results.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    with (out / "rates.csv").open("x", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "T_K",
                "model",
                "n",
                "hits",
                "unresolved",
                "k",
                "lower95",
                "upper95",
                "if_all_unresolved_cross",
                "k_2.75_A",
                "k_2.90_A",
                "half_step_k",
                "followed_k",
                "fit",
                "ratio",
            ]
        )
        for r in report["groups"]:
            c = r["primary"]
            w.writerow(
                [
                    r["T_K"],
                    r["model"],
                    r["n"],
                    c["hits"],
                    c["unresolved"],
                    c["k"],
                    *c["wilson95"],
                    c["if_all_unresolved_cross"],
                    r["outer"]["2.75"]["k"],
                    r["outer"]["2.90"]["k"],
                    r["half"]["k"],
                    r["followed"]["k"],
                    r["fit"],
                    r["ratio"],
                ]
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--folder", type=Path, default=ROOT)
    parser.add_argument("--replicate", action="store_true")
    args = parser.parse_args()
    if args.replicate:
        report = replicate(args.folder)
        with args.out.open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")
    else:
        report = compare(args.folder)
        save(report, args.out)
    print(report["summary"])
