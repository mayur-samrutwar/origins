"""Run the clock → scatter → electronic checks pipeline without product feedback."""

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from encounters import PAIRS, generate
from long_time import write
from native.handoff import export
from native.scatter import load, run


def first_ids(impact):
    """Diagnostic strata chosen by incoming offsets alone. Never assign a yield."""

    def first(which):
        hit = np.flatnonzero(which)
        return int(hit[0]) if len(hit) else None

    return first(impact <= 1.5), first(impact >= 4.0)


def trajectories(incoming, out, jobs, tasks):
    """Independent processes own their Metal contexts and never share orbitals."""
    from native.quantum import dynamic

    arguments = []
    for name, trial, spin, duration, dt, metal, start, reuse in tasks:
        key = "hydrogen" if name.startswith("h-") else "methyl"
        arguments.append(
            (incoming, out / name, trial, spin, duration, dt, "6-31g*", metal, start, reuse, key)
        )
    if len({a[1] for a in arguments}) != len(arguments):
        raise ValueError("Duplicate trajectory directory")
    if jobs == 1 or len(arguments) < 2:
        for args in arguments:
            dynamic(*args)
        return
    with ProcessPoolExecutor(
        max_workers=min(len(arguments), jobs), mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        pending = [pool.submit(dynamic, *args) for args in arguments]
        for task in pending:
            task.result()


def linked(clock, out, weights, n=512, seed=420, fs=1500, quantum=True, refine=True, jobs=1):
    if jobs < 1:
        raise ValueError("Expected one or more independent workers")
    incoming = out / "incoming"
    out.mkdir(parents=True, exist_ok=False)
    generate(clock, incoming, n, seed, 8.0)
    inventory = {}
    for key in PAIRS:
        cfg = json.loads((incoming / (key + ".json")).read_text())
        inventory[key] = dict(samples=cfg["trials"], pair_seconds=cfg["pair_seconds"])
    write(out / "availability.json", inventory)
    if not any(row["samples"] for row in inventory.values()):
        write(out / "results.json", dict(screen={}, quantum={}, clock={}, comparisons={}))
        return inventory
    screen = out / "screen"
    screen.mkdir()
    if quantum:
        from native.encounter_audit import audit
        from native.valence import check
        from native.correlated import check as coupled_cluster
        from native.threshold import threshold
        from encounter_report import compact, report

        (out / "vertical").mkdir()
        q = out / "quantum"
        q.mkdir()
        tasks = []
    for key, row in inventory.items():
        if not row["samples"]:
            continue
        folder = screen / key
        results = run(weights, incoming, folder, key, fs=fs)
        row.update({k: results[k] for k in ("completed", "close", "entry", "persistent", "failed")})
        write(out / "availability.json", inventory)
        if not quantum:
            continue
        audit(folder, incoming, out / "vertical" / (key + ".json"), key, True, 3)
        if key == "hydrogen":
            _, states = load(incoming, key)
            near, wide = first_ids(states["impact_A"])
            for idx, spin, tag in (
                (near, 0, "h-singlet"),
                (near, 2, "h-triplet"),
                (wide, 0, "h-wide"),
            ):
                if idx is not None:
                    tasks.append((tag, idx, spin, 320.0, 0.2, True, None, False))
            if near is not None and refine:
                tasks.append(("h-half", near, 0, 320.0, 0.1, False, None, False))
                tasks.append(("h-long", near, 0, 1000.0, 0.2, False, None, True))
        elif key == "methyl":
            frame = out / "cc_start.json"
            export(incoming, folder / "trace.npy", frame)
            if frame.exists():
                for spin, tag in ((0, "cc-singlet"), (2, "cc-triplet")):
                    tasks.append((tag, None, spin, 160.0, 0.2, True, frame, False))
                # Keep the trial id. Rewind to the initial 8 Å sphere and
                # recompute all forces from the electrons, including approach.
                idx = json.loads(frame.read_text())["trial"]
                for spin, tag in ((0, "direct-singlet"), (2, "direct-triplet")):
                    tasks.append((tag, idx, spin, 460.0, 0.2, True, None, True))
                if refine:
                    tasks.append(("cc-half", None, 0, 100.0, 0.1, False, frame, True))
    if refine and all(row["samples"] for row in inventory.values()):
        from native.mixed import mixed

        write(
            out / "refined.json",
            dict(first=n, duration_fs=fs, runs=[mixed(incoming, weights, n, 0.1, fs)]),
        )
    if quantum:
        trajectories(incoming, q, jobs, tasks)
        if (q / "h-singlet").exists():
            check(q / "h-singlet", out / "valence.json")
        for mode in ("h-singlet", "cc-singlet", "direct-singlet"):
            if (q / mode).exists():
                coupled_cluster(out, mode, out / ("check-" + mode + ".json"))
        if (q / "cc-singlet").exists() and (q / "h-singlet").exists():
            write(out / "separation.json", threshold(out))
        for key, row in inventory.items():
            if row["samples"]:
                compact(screen / key, key, out)
        if inventory["hydroxyl"]["samples"]:
            coupled_cluster(out, "hydroxyl", out / "check-hydroxyl.json")
            if refine:
                coupled_cluster(out, "hydroxyl", out / "diffuse.json", "aug-cc-pVDZ")
        write(out / "results.json", report(out, clock, available_only=True))
    return inventory


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("clock", type=Path, help="A long_time.py run directory")
    p.add_argument("weights", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--trials", type=int, default=512)
    p.add_argument("--seed", type=int, default=420)
    p.add_argument("--fs", type=float, default=1500.0, help="Duration of each screening trajectory")
    p.add_argument("--screen-only", action="store_true", help="Omit electronic calculations")
    p.add_argument("--no-refinement", action="store_true", help="Omit smaller timestep comparisons")
    p.add_argument(
        "--jobs", type=int, default=1, help="Concurrent independent electronic trajectories"
    )
    a = p.parse_args()
    print(
        linked(
            a.clock,
            a.out,
            a.weights,
            a.trials,
            a.seed,
            a.fs,
            not a.screen_only,
            not a.no_refinement,
            a.jobs,
        )
    )
