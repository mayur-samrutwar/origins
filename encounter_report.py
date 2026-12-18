"""Compact raw results, keeping complete trial lists, selected traces and all quantum frames."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from encounters import PAIRS
from long_time import digest, write, verify
from native.scatter import Edges, load

QUANTUM = (
    "h-singlet",
    "h-triplet",
    "h-wide",
    "h-half",
    "cc-singlet",
    "cc-triplet",
    "cc-half",
    "direct-singlet",
    "direct-triplet",
    "h-long",
)
ROOT = Path("evidence/encounters")


def obj(file):
    return json.loads(file.read_text())


def compact(folder, key, root=ROOT):
    data = obj(folder / "summary.json")
    audit = obj(root / "vertical" / (key + ".json"))
    if digest(folder / "summary.json") != audit["summary_sha256"]:
        raise ValueError("Wrong trajectory summary")
    ids = {r["trial"] for r in audit["frames"]}
    if key == "methyl" and (root / "cc_start.json").exists():
        ids.add(obj(root / "cc_start.json")["trial"])
    if key == "hydrogen":
        for name in ("h-singlet", "h-wide"):
            summary = root / "quantum" / name / "summary.json"
            if summary.exists():
                ids.add(obj(summary)["trial"])
    ids = np.asarray(sorted(ids), dtype=int)
    x = np.load(folder / "trace.npy", mmap_mode="r")
    if x.shape[:3] != (int(data["duration_fs"] / data["trace_stride_fs"]) + 1, 2, data["trials"]):
        raise ValueError("Wrong trace dimensions")
    dest = root / "screen"
    dest.mkdir(exist_ok=True)
    shutil.copyfile(folder / "summary.json", dest / (key + ".json"))
    np.savez_compressed(dest / (key + ".npz"), ids=ids, x=x[:, 0, ids], v=x[:, 1, ids])


def screen(root, key):
    folder = root / "screen"
    m = obj(folder / (key + ".json"))
    cfg, source = load(root / "incoming", key)
    check = obj(root / "vertical" / (key + ".json"))
    if (
        m["source"] != cfg
        or digest(folder / (key + ".json")) != check["summary_sha256"]
        or check["incoming_sha256"] != cfg["state_sha256"]
        or m["networks"] != 8
        or m["steps"] * m["dt_fs"] != m["duration_fs"]
        or m["frames_checked"] != m["steps"] + 1
    ):
        raise ValueError("Inconsistent inputs")
    with np.load(folder / (key + ".npz")) as p:
        ids, x, v = p["ids"], p["x"], p["v"]
    if not np.array_equal(x[0], source["x"][ids]) or not np.array_equal(v[0], source["v"][ids]):
        raise ValueError("Incident states differ")
    for frame in check["frames"]:
        k = round(frame["time_fs"] / m["trace_stride_fs"])
        q = x[k, list(ids).index(frame["trial"])]
        if not np.array_equal(q, frame["x_A"]):
            raise ValueError("Vertical check is not a saved frame")
    if key == "methyl" and (root / "cc_start.json").exists():
        launch = obj(root / "cc_start.json")
        k, i = launch["frame"], list(ids).index(launch["trial"])
        if not np.array_equal([x[k, i], v[k, i]], [launch["x"], launch["v"]]):
            raise ValueError("Altered handoff")
        if (
            not np.linalg.norm(x[k + 1, i, 0] - x[k + 1, i, 4])
            <= 3.0
            < np.linalg.norm(x[k, i, 0] - x[k, i, 4])
        ):
            raise ValueError("Missed entrance surface")
    if [r["id"] for r in m["rows"]] != list(range(cfg["trials"])):
        raise ValueError("Missing or repeated trial")
    for key_column in ("time_s", "energy_eV", "impact_A"):
        if not np.array_equal(source[key_column], [r[key_column] for r in m["rows"]]):
            raise ValueError("Incident trial metadata changed")
    failed = [r["id"] for r in m["rows"] if r["guard_step"] is not None]
    complete = [r for r in m["rows"] if r["guard_step"] is None]
    hits = [
        max((e["duration_fs"] for e in r["events"] if e["inter"]), default=-1) for r in complete
    ]
    counts = dict(
        completed=len(complete),
        failed=failed,
        close=sum(r["closest_A"] < 2.5 for r in complete),
        entry=sum(t >= 0 for t in hits),
        persistent=sum(t >= 50 for t in hits),
    )
    if any(m[k] != v for k, v in counts.items()):
        raise ValueError("Inconsistent screening totals")
    return dict(
        trials=len(m["rows"]),
        **counts,
        max_spread_eV_A=max((r["peak_force_spread_eV_A"] for r in complete), default=None),
        max_drift_eV=max((r["peak_drift_eV"] for r in complete), default=None),
    )


def read_track(folder):
    m = obj(folder / "summary.json")
    with np.load(folder / "trajectory.npz", allow_pickle=False) as d:
        x, v, forces, w = d["x"], d["v"], d["forces"], d["wbi"]
    rows = [json.loads(line) for line in (folder / "steps.jsonl").read_text().splitlines()]
    return m, x, v, forces, w, rows


def quantum(root, name):
    m, x, v, f, w, rows = read_track(root / "quantum" / name)
    cfg, state = load(root / "incoming", m["source"]["key"])
    dt = m["dt_fs"]
    if m["source"] != cfg or m["steps"] + 1 != len(rows) or m["steps"] * dt != m["duration_fs"]:
        raise ValueError("Incorrect quantum trajectory metadata")
    if "handoff" in m:
        start = obj(root / "cc_start.json")
        a, b = start.pop("x"), start.pop("v")
        if (
            m["handoff"] != start
            or start["incoming"] != cfg["state_sha256"]
            or m["trial"] != start["trial"]
            or hashlib.sha256(np.array([a, b]).tobytes()).hexdigest() != start["sha256"]
        ):
            raise ValueError("Handoff signature mismatch")
    else:
        a, b = state["x"][m["trial"]], state["v"][m["trial"]]
        if cfg["key"] == "methyl" and m["trial"] != obj(root / "cc_start.json")["trial"]:
            raise ValueError("Direct trajectory does not match the selected trial")
    if not np.array_equal([x[0], v[0]], [a, b]):
        raise ValueError("Position or velocity intervention at launch")
    # Verify both unforced halves of every velocity Verlet step.
    from metal import MASS, CONV

    mass = MASS[state["sp"], None]
    kick = (0.5 * dt * CONV / mass) * f
    half = v[:-1] + kick[:-1]
    if not np.array_equal(x[1:], x[:-1] + dt * half) or not np.array_equal(v[1:], half + kick[1:]):
        raise ValueError("Trajectory differs from the saved forces")
    r = np.linalg.norm(x[:, 0] - x[:, 4], axis=1)
    index = "W_CC" if cfg["key"] == "methyl" else "W_CH"
    if not np.allclose(r, [row["r_A"] for row in rows], atol=1e-12, rtol=0) or not np.array_equal(
        w[:, 0, 4], [row[index] for row in rows]
    ):
        raise ValueError("Electronic or distance trace mismatch")
    energ = np.array([row["potential_Eh"] for row in rows]) * 27.211386245988 + (v**2 * mass).sum(
        axis=(1, 2)
    ) / (2 * CONV)
    if not np.allclose(
        energ, [row["total_eV"] for row in rows], atol=1.0e-10, rtol=0
    ) or not np.isclose(abs(energ - energ[0]).max(), m["max_abs_drift_eV"], atol=1e-10, rtol=0):
        raise ValueError("Energy drift mismatch")
    if not np.allclose(energ - energ[0], [row["drift_eV"] for row in rows], atol=1e-10, rtol=0):
        raise ValueError("Energy history mismatch")
    if m["gpu_builds"] not in (0, 2 * len(rows)) or (m["device"] != "CPU" and not m["gpu_builds"]):
        raise ValueError("Missing electronic checks")
    if (
        m["spin"] != (2 if "triplet" in name else 0)
        or max(abs(row["S2"] - m["spin"]) for row in rows) > 1.0e-6
        or max(row["max_JK_error_Eh"] for row in rows) != m["max_JK_error_Eh"]
        or m["max_JK_error_Eh"] > 2.0e-10
        or not all(np.isfinite(a).all() for a in (x, v, f, w))
    ):
        raise ValueError("Invalid electronic data")
    track = Edges(1, state["sp"], 4)
    for k, q in enumerate(x):
        if rows[k]["step"] != k or rows[k]["time_fs"] != k * dt or track.inspect(q[None], k).any():
            raise ValueError("Inconsistent quantum step")
    if track.report(0, dt, len(x) - 1) != m["events"]:
        raise ValueError("Contact history mismatch")
    pair = next((item for item in m["events"] if item["atoms"] == [0, 4]), {})
    peak = int(w[:, 0, 4].argmax())
    window = w[-round(50 / dt) - 1 :, 0, 4]
    return dict(
        trial=m["trial"],
        fs=m["duration_fs"],
        time_of_peak_fs=peak * dt,
        initial_W=float(w[0, 0, 4]),
        peak_W=float(w[peak, 0, 4]),
        final_W=float(w[-1, 0, 4]),
        last_50_fs_W_range=[float(window.min()), float(window.max())],
        first_A=float(r[0]),
        minimum_A=float(r.min()),
        final_A=float(r[-1]),
        entries=pair.get("entries", 0),
        longest_fs=pair.get("duration_fs", 0),
        max_drift_eV=m["max_abs_drift_eV"],
        checks=m["gpu_builds"],
        max_JK_error_Eh=m["max_JK_error_Eh"],
    )


def sensitivity(root, filename):
    study = obj(root / filename)
    n = study["first"]
    comparisons = []
    for run in study["runs"]:
        comparison = dict(dt_fs=run["dt_fs"], trials=4 * n, channels={})
        for key, result in run["trials"].items():
            m = obj(root / "screen" / (key + ".json"))
            if (
                study["duration_fs"] != m["duration_fs"]
                or len(result["drift_eV"]) != n
                or ("sources" in run and run["sources"][key] != m["source"]["state_sha256"])
            ):
                raise ValueError("Different inputs or integration window")
            rows = m["rows"][:n]
            failed = {r["id"] for r in rows if r["guard_step"] is not None}
            stopped = set(result["guard"])
            if "longest_fs" in result:
                lengths = np.array(result["longest_fs"])
                valid = np.array(result["guard_step"]) < 0
                if (
                    np.flatnonzero(valid & (lengths >= 50)).tolist() != result["persistent"]
                    or np.flatnonzero(~valid).tolist() != result["guard"]
                ):
                    raise ValueError("Inconsistent refined records")
            ids = sorted(set(range(n)) - failed - stopped)
            old = {
                r["id"]
                for r in rows
                if r["guard_step"] is None
                and any(e["inter"] and e["duration_fs"] >= 50 for e in r["events"])
            }
            new = set(result["persistent"])
            if new & stopped or not (new | stopped) <= set(range(n)):
                raise ValueError("Invalid trial indices")
            comparison["channels"][key] = dict(
                compared=len(ids),
                stopped=sorted(stopped),
                persistent=len(new),
                retained=len(new & old),
                gained=sorted(new - old - failed),
                lost=sorted(old - new - stopped),
                original_median_peak_drift_eV=float(
                    np.median([rows[i]["peak_drift_eV"] for i in ids])
                ),
                median_peak_drift_eV=float(np.median([result["drift_eV"][i] for i in ids])),
            )
        comparisons.append(comparison)
    return comparisons


def context(root, clock, keys=PAIRS):
    # Rates encoded in the clock are an independent comparison, never used to label encounters.
    log = verify(clock)
    data = {}
    for key in keys:
        pair = PAIRS[key]
        cfg, _ = load(root / "incoming", key)
        if (
            cfg["summary_sha256"] != digest(clock / "summary.json")
            or cfg["events_sha256"] != log["events_sha256"]
        ):
            raise ValueError("Clock or event file changed")
        events = {
            eq: n
            for eq, n in log["counts"].items()
            if sorted(eq.split(" => ")[0].split(" + ")) == sorted(pair)
        }
        crossings = cfg["expected_gas_crossings"]
        data[key] = dict(
            clock_events=events,
            estimated_crossings=crossings,
            events_per_estimated_crossing=sum(events.values()) / crossings,
        )
    return data


def report(root, clock=Path("evidence/long/hour"), available_only=False):
    keys = tuple(
        k for k in PAIRS if not available_only or obj(root / "incoming" / (k + ".json"))["trials"]
    )
    tracks = tuple(n for n in QUANTUM if not available_only or (root / "quantum" / n).is_dir())
    return dict(
        screen={key: screen(root, key) for key in keys},
        quantum={name: quantum(root, name) for name in tracks},
        clock=context(root, clock, keys),
        comparisons={
            f: sensitivity(root, f)
            for f in ["mixed.json", "regrouped.json", "refined.json"]
            if (root / f).exists()
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--clock", type=Path, default=Path("evidence/long/hour"))
    p.add_argument(
        "--available-only",
        action="store_true",
        help="Summarize a run with fewer channels or trajectories",
    )
    p.add_argument("--compact", type=Path, help="A linked.py screen directory")
    args = p.parse_args()
    if args.compact:
        for key in PAIRS:
            if args.available_only and not obj(args.root / "incoming" / (key + ".json"))["trials"]:
                continue
            compact(args.compact / key, key, args.root)
    write(args.root / "results.json", report(args.root, args.clock, args.available_only))
