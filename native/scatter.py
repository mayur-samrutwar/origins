"""Unrestrained, nonperiodic incoming-pair trials. Each row is a separate system."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from metal import CONV, HCNO, MASS, Engine
from run import MINIMUM, SUM


def load(proposals, key):
    config = json.loads((proposals / (key + ".json")).read_text())
    if not config["trials"]:
        raise ValueError("Reactants absent")
    with np.load(proposals / (key + ".npz"), allow_pickle=False) as saved:
        state = dict(saved)
    h = hashlib.sha256()
    for name in sorted(state):
        h.update(name.encode())
        h.update(np.ascontiguousarray(state[name]).tobytes())
    if (
        h.hexdigest() != config["state_sha256"]
        or "".join(HCNO[k] for k in state["sp"]) != config["species"]
    ):
        raise ValueError("Changed incoming states")
    return config, state


class Trials:
    def __init__(self, weights, sp, n):
        self.shape = (n, len(sp), 3)
        codes = np.tile(sp, n)
        self.order = np.argsort(codes, kind="stable")
        self.inverse = np.argsort(self.order)
        self.gpu = Engine(weights, codes[self.order], 64.0, compress=False)
        self.gpu.split_trials(self.order // len(sp))

    def evaluate(self, x):
        _, f, _ = self.gpu.evaluate(x.reshape(-1, 3)[self.order])
        force = f.mean(axis=0)
        d = f - force
        spread = np.einsum("kij,kij->i", d, d) / len(f)
        return (
            self.gpu.trial_energy.mean(axis=0),
            force[self.inverse].reshape(self.shape),
            np.sqrt(spread[self.inverse].reshape(self.shape[:2]).max(axis=1)),
        )


class Edges:
    def __init__(self, n, sp, first):
        i, j = np.triu_indices(len(sp), 1)
        self.i, self.j = i, j
        self.cross = (i < first) & (j >= first)
        # Both incoming templates have star topologies.
        self.initial = ((i == 0) & (j < first)) | (i == first)
        self.sum = SUM[sp[i], sp[j]]
        self.guard = MINIMUM[sp[i], sp[j]]
        self.alive = np.ones(n, bool)
        self.stop = np.full(n, -1)
        self.best = np.full((n, len(i)), np.inf)
        self.peak = np.zeros_like(self.best)
        self.start = np.full(self.best.shape, -1, dtype=int)
        self.longest = np.full_like(self.start, -1)
        self.at = np.full_like(self.start, -1)
        self.hits = np.zeros_like(self.start)

    def inspect(self, x, k):
        d = x[:, self.i] - x[:, self.j]
        r = np.sqrt(np.einsum("nij,nij->ni", d, d))
        stop = self.alive & np.any(r < self.guard, axis=1)
        self.stop[stop] = k
        self.alive[stop] = False
        ok = self.alive[:, None]
        np.minimum(r, self.best, out=self.best, where=ok)
        np.maximum(r, self.peak, out=self.peak, where=ok)
        ratio = r / self.sum
        enter = np.where(self.initial, ratio > 1.35, ratio <= 1.20)
        stay = np.where(self.initial, ratio >= 1.20, ratio <= 1.35)
        new = ok & enter & (self.start < 0)
        self.hits += new
        self.start[new] = k
        self.start[~(stay & ok)] = -1
        update = (self.start >= 0) & (k - self.start > self.longest)
        self.at[update] = self.start[update]
        self.longest[update] = k - self.start[update]
        return stop

    def report(self, row, dt, steps):
        records = []
        for j in np.flatnonzero(self.hits[row]):
            start = int(self.at[row, j])
            end = start + int(self.longest[row, j])
            records.append(
                dict(
                    atoms=[int(self.i[j]), int(self.j[j])],
                    kind="stretch" if self.initial[j] else "approach",
                    inter=bool(self.cross[j]),
                    entries=int(self.hits[row, j]),
                    min_A=float(self.best[row, j]),
                    max_A=float(self.peak[row, j]),
                    start_fs=start * dt,
                    end_fs=end * dt,
                    duration_fs=(end - start) * dt,
                    active_at_end=bool(
                        self.start[row, j] >= 0 and self.alive[row] and end == steps
                    ),
                )
            )
        return records


def run(weights, proposals, out, key, dt=0.2, fs=1500.0, limit=None, indices=None):
    if not (
        0 < dt <= 0.2
        and fs >= 2
        and np.isclose(fs / 2, round(fs / 2))
        and np.isclose(2 / dt, round(2 / dt))
    ):
        raise ValueError(
            "Choose a positive step ≤0.2 fs dividing 2 fs and a multiple of 2 fs for duration"
        )
    config, source = load(proposals, key)
    ids = np.arange(config["trials"])[:limit] if indices is None else np.asarray(indices)
    if (
        len(ids) == 0
        or len(np.unique(ids)) != len(ids)
        or min(ids) < 0
        or max(ids) >= config["trials"]
    ):
        raise ValueError("Invalid trial range")
    sp = source["sp"]
    n = len(ids)
    x, v = source["x"][ids].copy(), source["v"][ids].copy()
    starts = x.copy()
    mass = MASS[sp, None]
    half = 0.5 * dt * CONV / mass
    checks = Edges(n, sp, config["first_size"])
    batch = Trials(weights, sp, n)
    eng = batch.gpu
    out.mkdir(parents=True, exist_ok=False)
    stride = round(2 / dt)
    steps = round(fs / dt)
    trace = np.lib.format.open_memmap(
        out / "trace.npy", mode="w+", dtype="<f8", shape=(steps // stride + 1, 2, n, len(sp), 3)
    )
    drift = np.zeros(n)
    disagreement = np.zeros(n)
    start = time.perf_counter()
    gpu_s = 0.0
    f = None
    for step in range(steps + 1):
        if step:
            v += half * f
            x += dt * v
        stop = checks.inspect(x, step)
        if stop.any():
            # Quarantine failed rows. They cannot affect another trial.
            x[stop] = starts[stop]
            v[stop] = 0.0
        potential, f, sigma = batch.evaluate(x)
        gpu_s += eng.timing[0]
        f[~checks.alive] = 0.0
        if step:
            v += half * f
        E = potential + (v * v * mass).sum(axis=(1, 2)) / (2 * CONV)
        if not step:
            initial = E.copy()
        np.maximum(drift, abs(E - initial), out=drift, where=checks.alive)
        np.maximum(disagreement, sigma, out=disagreement, where=checks.alive)
        if step % stride == 0:
            trace[step // stride, 0] = x
            trace[step // stride, 1] = v
            if stop.any() or not checks.alive.all():
                trace[step // stride, :, ~checks.alive] = np.nan
        if step % 500 == 0 or step == steps:
            print(
                key,
                step,
                steps,
                "elapsed",
                round(time.perf_counter() - start, 2),
                "flagged",
                int(np.sum(np.any(checks.longest[:, checks.cross] * dt >= 50.0, axis=1))),
                "stopped",
                sum(~checks.alive),
                flush=True,
            )
    wall = time.perf_counter() - start
    eng.close()
    trace.flush()
    rows = []
    for r, j in enumerate(ids):
        rows.append(
            dict(
                id=int(j),
                time_s=float(source["time_s"][j]),
                impact_A=float(source["impact_A"][j]),
                energy_eV=float(source["energy_eV"][j]),
                closest_A=float(checks.best[r, checks.cross].min()),
                guard_step=int(checks.stop[r]) if not checks.alive[r] else None,
                peak_drift_eV=float(drift[r]),
                peak_force_spread_eV_A=float(disagreement[r]),
                events=checks.report(r, dt, steps),
            )
        )
    complete = checks.alive
    close = np.min(checks.best[:, checks.cross], axis=1) < 2.5
    dur = np.max(checks.longest[:, checks.cross], axis=1) * dt
    record = dict(
        source=config,
        dt_fs=dt,
        steps=steps,
        frames_checked=steps + 1,
        duration_fs=steps * dt,
        trials=n,
        device=eng.device,
        weights_sha256=eng.sha,
        networks=eng.m,
        elapsed_s=wall,
        # Device timestamps can be unavailable even after a completed command.
        gpu_s=gpu_s if 0 < gpu_s <= wall else None,
        completed=int(complete.sum()),
        close=int(sum(complete & close)),
        entry=int(sum(complete & (dur >= 0))),
        persistent=int(sum(complete & (dur >= 50))),
        failed=ids[~complete].tolist(),
        trace_stride_fs=dt * stride,
        rows=rows,
    )
    (out / "summary.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(
        {
            k: record[k]
            for k in ("trials", "completed", "close", "entry", "persistent", "elapsed_s")
        },
        flush=True,
    )
    return record


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("incoming", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("key", choices=["oxygen", "methyl", "hydrogen", "hydroxyl"])
    p.add_argument("--dt", type=float, default=0.2)
    p.add_argument("--fs", type=float, default=1500.0)
    p.add_argument("--limit", type=int)
    p.add_argument("--indices", type=int, nargs="+")
    a = p.parse_args()
    run(a.weights, a.incoming, a.out, a.key, a.dt, a.fs, a.limit, a.indices)
