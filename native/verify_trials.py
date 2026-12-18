"""Benchmark independent trial batching at fixed work and unchanged weights."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from metal import Engine
from scatter import Trials, load


def check(weights, incoming, folder, n=64, reference=False):
    cfg, states = load(incoming, "oxygen")
    trace = np.load(folder / "trace.npy", mmap_mode="r")
    if not np.array_equal(trace[0, 0], states["x"]):
        raise ValueError("Different starting conditions")
    # The benchmark holds the number and order of physical trials fixed.
    # Use several geometries, including encounters, before guards are reached.
    frames = [trace[k, 0, :n].copy() for k in (0, 200, 300, 400)]
    if not np.isfinite(frames).all() or any(np.ptp(x, axis=1).max() > 60 for x in frames):
        raise ValueError("Require valid positions in the isolated reference box")
    sp = states["sp"]
    size = len(sp)
    order = np.argsort(sp, kind="stable")
    batch = Trials(weights, sp, n)
    fast = batch.gpu
    slow = Engine(weights, sp[order], 128.0, compress=False)
    one = np.argsort(order)
    trial_id = batch.order // size
    atom_id = batch.order % size

    def serial(x):
        energies = []
        forces = []
        contacts = []
        for r, xyz in enumerate(x):
            e, f, c = slow.evaluate(xyz[order], always=True)
            energies.append(e.copy())
            forces.append(f[:, one])
            for i, j, d in c:
                contacts.append((r, order[i], order[j], d))
        return np.stack(energies, axis=1), np.stack(forces, axis=1), sorted(contacts)

    def grouped(x):
        _, force, c = fast.evaluate(x.reshape(-1, 3)[batch.order])
        if np.any(trial_id[c["i"]] != trial_id[c["j"]]):
            raise ArithmeticError("Cross-trial contact")
        contacts = sorted((trial_id[i], atom_id[i], atom_id[j], d) for i, j, d in c)
        return fast.trial_energy.copy(), force[:, batch.inverse].reshape(8, n, size, 3), contacts

    serial(frames[0][:1])
    grouped(frames[0])
    ts, tb = [], []
    diff_e = diff_f = 0.0
    pairs = 0
    errs = {"serial": [], "grouped": []}
    if reference:
        from validate import reference as build

        ref = build(weights)
    for index, x in enumerate(frames):
        results = {}
        for fn, times in (
            [(serial, ts), (grouped, tb)] if index % 2 == 0 else [(grouped, tb), (serial, ts)]
        ):
            when = time.perf_counter()
            results[fn] = fn(x)
            times.append(time.perf_counter() - when)
        es, fs, cs = results[serial]
        eb, fb, cb = results[grouped]
        if cs != cb:
            raise ArithmeticError("Different contact lists")
        pairs += len(cb)
        diff_e = max(diff_e, float(abs(es - eb).max()))
        diff_f = max(diff_f, float(abs(fs - fb).max()))
        if reference:
            ee, ff = zip(*(ref(sp[order], xyz[order], 128.0) for xyz in x))
            e64 = np.stack(ee, axis=1)
            f64 = np.stack(ff, axis=1)[:, :, one]
            for key, e, f in (("serial", es, fs), ("grouped", eb, fb)):
                errs[key].append((e - e64, f - f64))
    errors = {}
    if reference:
        for key, values in errs.items():
            de, df = map(np.array, zip(*values))
            errors[key] = dict(
                max_eV=float(abs(de).max()),
                max_eV_A=float(abs(df).max()),
                rms_eV=float(np.sqrt(np.mean(de**2))),
                rms_eV_A=float(np.sqrt(np.mean(df**2))),
            )
    fast.close()
    slow.close()
    return dict(
        trials=n,
        geometries_fs=[0, 400, 600, 800],
        models=8,
        serial_s=ts,
        grouped_s=tb,
        total_speedup=sum(ts) / sum(tb),
        device=fast.device,
        contacts=pairs,
        identical_contacts=True,
        max_abs_force_delta_eV_A=diff_f,
        max_abs_energy_delta_eV=diff_e,
        weights_sha256=fast.sha,
        source=cfg["state_sha256"],
        **({"double": errors} if reference else {}),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("weights", "incoming", "run", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("--double", action="store_true")
    a = p.parse_args()
    result = check(a.weights, a.incoming, a.run, reference=a.double)
    print(result)
    a.out.write_text(json.dumps(result, indent=2) + "\n")
