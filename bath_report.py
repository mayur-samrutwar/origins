"""Reconstruct detached energies and test the simulation records without a GPU."""

import argparse
import json
from pathlib import Path

import numpy as np

from bath import CONV, KEYS, MASS, R, digest, fingerprint, write
from bath_benchmark import benchmark, timescale
from bath_score import score

ROOT = Path("evidence/bath")


def read(folder):
    meta = json.loads((folder / "summary.json").read_text())
    with (
        np.load(folder / "start.npz") as f,
        np.load(folder / "end.npz") as e,
        np.load(folder / "history.npz") as p,
    ):
        state, end, steps, series = dict(f), dict(e), p["steps"], p["series"]
    if (
        fingerprint(state) != meta["input_sha256"]
        or fingerprint(end) != meta["output_sha256"]
        or digest(folder / "history.npz") != meta["history_sha256"]
    ):
        raise ValueError("Changed trajectory")
    if (
        steps[0] != 0
        or steps[-1] != meta["steps"]
        or not np.all(np.diff(steps) > 0)
        or not np.array_equal(state["ids"][:2], [-2, -1])
        or series.shape != (len(steps), len(state["ids"]), 5)
    ):
        raise ValueError("Incomplete trajectory")
    return meta, state, end, steps, series


def kinetic(state, v):
    core = state["mol"] < 0
    g = state["group"][core]
    mass = MASS[state["sp"][core]]
    p = np.stack([np.bincount(g, weights=a * mass) for a in v[core].T])
    com = np.sum(p * p, axis=0) / (2 * CONV * np.bincount(g, weights=mass))
    total = np.bincount(g, weights=mass * np.sum(v[core] ** 2, axis=1)) / (2 * CONV)
    return total - com, com


def distances(meta, s, x):
    edge = meta["side_A"]
    near = []
    pair = []
    for a, b, n in zip(s["offset"], s["offset"][1:], s["size"]):
        q = x[a:b]
        d = q[:n, None] - q[None, n:]
        d -= edge * np.rint(d / edge)
        near.append(np.min(np.linalg.norm(d, axis=-1), initial=R))
        delta = q[0] - q[4]
        pair.append(np.linalg.norm(delta - edge * np.rint(delta / edge)))
    return np.asarray(pair), np.asarray(near)


def maximum(a):
    return float(np.max(a)) if a.size else None


def minimum(a):
    return float(np.min(a)) if a.size else None


def measure(folder, checks):
    m, s, e, _steps, history = read(folder)
    if m["weights_sha256"] != checks["weights_sha256"]:
        raise ValueError("Wrong potential reference")
    if m["input_sha256"] != checks["input_sha256"]:
        raise ValueError("Different initial sample")
    if m["dt_fs"] == 0.2 and (m["input_sha256"], m["output_sha256"]) != (
        checks["input_sha256"],
        checks["output_sha256"],
    ):
        raise ValueError("Inconsistent benchmark")
    channel = s["channel"]
    if not np.array_equal(channel, s["ids"] % 2):
        raise ValueError("Misidentified pair")
    sampled = history[:, :, 1] < R
    if (
        not np.array_equal(sampled, np.isnan(history[:, :, 2]))
        or not np.isfinite(history[:, :, [0, 1, 3, 4]]).all()
    ):
        raise ValueError("Energy used inside the interaction range")
    relative = []
    for j, x, v, tag in [(0, s["x"], s["v"], "initial"), (-1, e["final_x"], e["final_v"], "final")]:
        r, d = distances(m, s, x)
        np.testing.assert_allclose(history[j, :, :2], np.column_stack((r, d)), rtol=0, atol=2e-12)
        k, t = kinetic(s, v)
        np.testing.assert_allclose(history[j, :, 3], t, rtol=0, atol=1e-11)
        internal = e[tag + "_core"] + k
        internal[:, d < R] = np.nan
        np.testing.assert_allclose(history[j, :, 2], internal.mean(axis=0), rtol=0, atol=1e-10)
        relative.append(internal - np.asarray(checks["separated"]["thresholds_eV"])[channel].T)
    target, near = distances(m, s, e["closest_x"])
    np.testing.assert_allclose(near, e["closest_A"], rtol=0, atol=2.0e-12)
    active = e["first"] >= 0
    if (
        np.any(active[:2])
        or not np.array_equal(near < R, active)
        or np.any((e["first"] == 0) != sampled[0])
        or np.any((e["last"] == m["steps"]) != sampled[-1])
    ):
        raise ValueError("Invalid exposure records")
    # Compare only from one *detached* state to the next. No assignment of
    # the pair/gas interaction energy while the neighbourhoods overlap.
    bracket = active & (e["first"] > 0) & (e["last"] < m["steps"])
    detached = ~sampled[-1]
    loss = history[0, :, 2] - history[-1, :, 2]
    adjusted = loss - loss[channel]
    recoil = history[-1, :, 3] - history[0, :, 3]
    delta = e["final_energy_eV"] - e["initial_energy_eV"]
    gas_gain = delta + loss - recoil
    np.testing.assert_allclose(delta, history[-1, :, 4], rtol=0, atol=1.0e-10)
    if np.any(abs(delta) > e["peak_drift_eV"] + 1.0e-11):
        raise ValueError("Inconsistent drift")
    initial, final = relative
    margin = final.mean(axis=0)
    trial = np.asarray(checks["separated"]["thresholds_eV"]).mean(axis=1)[channel]
    all_margin = history[:, :, 2] - trial
    final_compact = history[-1, :, 0] <= 1.35 * np.where(channel == 0, 1.07, 1.52)
    contact = e["longest_fs"] >= 50
    # A flag would call for further electronic work. A trial dissociation
    # geometry is an upper bound to a minimum, never a proof of stability.
    inspect = bracket & contact & final_compact & (margin < 0)
    records = []
    for i in np.flatnonzero(active):
        uid = s["ids"][i]
        step, a, b = e["where"][i]
        if not (
            s["group"][a] == s["group"][b] == i
            and s["mol"][a] < 0 <= s["mol"][b]
            and 0 <= e["first"][i] <= step <= e["last"][i] <= m["steps"]
        ):
            raise ValueError("Invalid closest-approach record")
        xyz = e["closest_x"]
        dif = xyz[a] - xyz[b]
        dif -= m["side_A"] * np.rint(dif / m["side_A"])
        np.testing.assert_allclose(np.linalg.norm(dif), near[i], rtol=0, atol=1.0e-12)
        item = {
            "id": int(uid),
            "channel": KEYS[channel[i]],
            "gas": m["species"][s["tags"][i - 2, s["mol"][b]]],
            "closest_A": float(near[i]),
            "target_at_closest_A": float(target[i]),
            "closest_fs": float(step * m["dt_fs"]),
            "first_fs": float(e["first"][i] * m["dt_fs"]),
            "last_fs": float(e["last"][i] * m["dt_fs"]),
            "bracketed": bool(bracket[i]),
            "detached_end": bool(detached[i]),
            "longest_fs": float(e["longest_fs"][i]),
            "drift_eV": float(e["peak_drift_eV"][i]),
            "end_excess_eV": float(margin[i]) if detached[i] else None,
            "review": bool(inspect[i]),
        }
        if bracket[i]:
            item.update(
                raw_loss_eV=float(loss[i]),
                loss_vs_vacuum_eV=float(adjusted[i]),
                recoil_eV=float(recoil[i]),
                gas_gain_eV=float(gas_gain[i]),
            )
        records.append(item)
    channels = {}
    for c, name in enumerate(KEYS):
        group = (channel == c) & (s["ids"] >= 0)
        free = group & detached
        closed = group & bracket
        channels[name] = {
            "cells": int(group.sum()),
            "in_range": int((group & active).sum()),
            "under_3A": int((group & (near < 3.0)).sum()),
            "under_2_5A": int((group & (near < 2.5)).sum()),
            "already_in_range": int((group & sampled[0]).sum()),
            "still_in_range": int((group & sampled[-1]).sum()),
            "bracketed": int(closed.sum()),
            "detached_end": int(free.sum()),
            "min_end_excess_eV": minimum(margin[free]),
            "min_member_end_excess_eV": minimum(final[:, free]),
            "min_sampled_excess_eV": minimum(all_margin[:, group][~sampled[:, group]]),
            "max_loss_vs_vacuum_eV": maximum(adjusted[closed]),
            "min_loss_vs_vacuum_eV": minimum(adjusted[closed]),
            "max_raw_loss_eV": maximum(loss[closed]),
            "max_gas_gain_eV": maximum(gas_gain[closed]),
            "max_peak_drift_eV": maximum(e["peak_drift_eV"][group]),
            "max_force_disagreement_eV_A": maximum(e["peak_spread_eV_A"][group]),
            "contact_50fs": int((group & contact).sum()),
            "max_contact_fs": maximum(e["longest_fs"][group]),
            "flagged_for_review": int((group & inspect).sum()),
            "vacuum": {
                "initial_excess_eV": float(initial[:, c].mean()),
                "final_excess_eV": float(margin[c]),
                "longest_fs": float(e["longest_fs"][c]),
                "final_A": float(history[-1, c, 0]),
                "min_target_A": float(e["min_target_A"][c]),
                "peak_drift_eV": float(e["peak_drift_eV"][c]),
            },
        }
    return {
        "dt_fs": m["dt_fs"],
        "duration_fs": m["duration_fs"],
        "gas_counts": np.bincount(s["tags"].ravel(), minlength=4).tolist(),
        "channels": channels,
        "exposures": records,
    }


def report(root=ROOT):
    checks = json.loads((root / "checks.json").read_text())
    result = {"benchmark": benchmark()}
    meta = json.loads((root / "primary/summary.json").read_text())
    half = json.loads((root / "half/summary.json").read_text())
    if (
        meta["steps"] * 2 != half["steps"]
        or meta["dt_fs"] != 0.2
        or half["dt_fs"] != 0.1
        or meta["duration_fs"] != half["duration_fs"]
    ):
        raise ValueError("Expected the same duration at 0.2 and 0.1 fs")
    result["all_N2_estimate"] = timescale(meta["temperature_K"], meta["density_A3"])
    for name in ["primary", "half"]:
        result[name] = measure(root / name, checks)
        result[name]["static_errors"] = score(root / name / "ani.csv", root / name)
        direct = json.loads((root / name / "direct.json").read_text())
        if direct["source"] != (meta if name == "primary" else half)["output_sha256"]:
            raise ValueError("Wrong run for endpoint check")
        subset = [item for item in result[name]["exposures"] if item["bracketed"]]
        errors = []
        for a, b in zip(subset, direct["complete"], strict=True):
            if a["id"] != b["id"]:
                raise ValueError("Mismatched energy check")
            errors.extend(abs(a[k] - b[k]) for k in ("raw_loss_eV", "gas_gain_eV"))
        if errors and max(errors) > 5.0e-4:
            raise ArithmeticError("Endpoint energy disagreement")
        result[name]["max_direct_difference_eV"] = max(errors, default=None)
    a, b = [result[k]["exposures"] for k in ("primary", "half")]
    both = []
    for item in a:
        other = next((j for j in b if j["id"] == item["id"]), None)
        if other and other["bracketed"] and item["bracketed"]:
            both.append(
                {
                    "id": item["id"],
                    "primary_eV": item["loss_vs_vacuum_eV"],
                    "half_eV": other["loss_vs_vacuum_eV"],
                }
            )
    result["paired_losses"] = both
    result["replication"] = {
        "shared_exposures": len({r["id"] for r in a} & {r["id"] for r in b}),
        "mean_abs_change_eV": float(np.mean([abs(t["primary_eV"] - t["half_eV"]) for t in both]))
        if both
        else None,
        "same_sign": sum(t["primary_eV"] * t["half_eV"] > 0 for t in both),
    }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    result = report(args.root)
    if args.output:
        write(args.output, result)
    else:
        print(json.dumps(result, indent=2, allow_nan=False))
