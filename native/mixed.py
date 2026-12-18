"""Timestep and batch-composition checks on the same fixed prefix of every sample."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from metal import CONV, MASS, Engine
from scatter import Edges, load

KEYS = ("oxygen", "methyl", "hydrogen", "hydroxyl")


def mixed(inputs, weights, n, dt, duration):
    groups = []
    hashes = {}
    for key in KEYS:
        meta, d = load(inputs, key)
        hashes[key] = meta["state_sha256"]
        if not 1 <= n <= meta["trials"]:
            raise ValueError("Invalid prefix size")
        groups.append((d, Edges(n, d["sp"], meta["first_size"])))
    sp = np.concatenate([np.tile(d["sp"], n) for d, _ in groups])
    trial = np.concatenate(
        [np.repeat(np.arange(n) + i * n, len(d["sp"])) for i, (d, _) in enumerate(groups)]
    )
    x, v = (np.vstack([d[key][:n].reshape(-1, 3) for d, _ in groups]) for key in ("x", "v"))
    initial = x.copy()
    force = None
    order = np.argsort(sp, kind="stable")
    inverse = np.argsort(order)
    mass = MASS[sp, None]
    half = 0.5 * dt * CONV / mass
    peak = np.zeros(len(groups) * n)
    steps = round(duration / dt)
    if not (0 < dt <= 0.2 and steps * dt == duration and steps >= 1):
        raise ValueError("Invalid integration time")
    with Engine(weights, sp[order], 64.0, compress=False) as gpu:
        gpu.split_trials(trial[order])
        start = time.perf_counter()
        for k in range(steps + 1):
            if k:
                v += half * force
                x += dt * v
            first = 0
            for d, mon in groups:
                after = first + n * len(d["sp"])
                mon.inspect(x[first:after].reshape(n, -1, 3), k)
                first = after
            active = np.concatenate([mon.alive for _, mon in groups])
            if not active.all():
                mask = ~active[trial]
                x[mask] = initial[mask]
                v[mask] = 0.0
            forces = gpu.evaluate(x[order])[1]
            force = forces.mean(axis=0)[inverse]
            if not active.all():
                force[mask] = 0.0
            if k:
                v += half * force
            kin = np.bincount(trial, weights=(v * v * mass).sum(axis=1)) / (2 * CONV)
            total = gpu.trial_energy.mean(axis=0) + kin
            if k == 0:
                base = total.copy()
            np.maximum(peak, abs(total - base), out=peak, where=active)
            if k % 1000 == 0:
                print(dt, k, steps, round(time.perf_counter() - start, 1), flush=True)
        elapsed = time.perf_counter() - start
    trials = {}
    for i, (key, (d, mon)) in enumerate(zip(KEYS, groups)):
        dur = mon.longest[:, mon.cross].max(axis=1) * dt
        trials[key] = dict(
            longest_fs=dur.tolist(),
            guard_step=mon.stop.tolist(),
            guard=np.flatnonzero(~mon.alive).tolist(),
            persistent=np.flatnonzero(mon.alive & (dur >= 50)).tolist(),
            close=np.flatnonzero(mon.alive & (mon.best[:, mon.cross].min(axis=1) < 2.5)).tolist(),
            drift_eV=peak[n * i : n * (i + 1)].tolist(),
        )
    return dict(
        dt_fs=dt,
        elapsed_s=elapsed,
        device=gpu.device,
        atoms=len(sp),
        sources=hashes,
        weights_sha256=gpu.sha,
        networks=gpu.m,
        trials=trials,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("weights", "incoming", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", type=int, default=64)
    p.add_argument("--fs", type=float, default=1500.0)
    p.add_argument("--dt", type=float, nargs="+", default=[0.2, 0.1])
    a = p.parse_args()
    runs = [mixed(a.incoming, a.weights, a.first, dt, a.fs) for dt in a.dt]
    a.out.write_text(
        json.dumps(dict(first=a.first, duration_fs=a.fs, runs=runs), indent=2, allow_nan=False)
        + "\n"
    )
