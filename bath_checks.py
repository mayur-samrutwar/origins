"""Check periodic batching and compute separated fragment references on the same potential."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from bath import Engine, R, fingerprint, layout, write


def references(weights):
    # Finite trial geometries give upper bounds to minima, not reaction barriers.
    rho, h = np.meshgrid(np.arange(95, 119, 1) * 0.01, np.arange(0, 61, 1) * 0.01)

    def evaluate(r, z):
        n = r.size
        x = np.zeros((n, 5, 3))
        a = np.arange(3) * 2 * np.pi / 3
        x[:, 1:4, :2] = r.reshape(-1, 1, 1) * np.stack([np.cos(a), np.sin(a)], axis=1)
        x[:, 0, 2] = z.ravel()
        x[:, 4, 0] = 10.0
        sp = np.tile([1, 0, 0, 0, 0], n)
        order = np.argsort(sp, kind="stable")
        with Engine(weights, sp[order], 32.0, compress=False) as gpu:
            gpu.split_trials((order // 5), periodic_tags=(order % 5 != 4))
            gpu.evaluate(x.reshape(-1, 3)[order])
            methyl = gpu.tagged_energy.copy()
            hydrogen = gpu.trial_energy - methyl
            if np.ptp(hydrogen, axis=1).max() > 1.0e-11:
                raise ArithmeticError("Inconsistent isolated H energy")
            best = np.argmin(methyl.mean(axis=0))
            return float(r.flat[best]), float(z.flat[best]), methyl[:, best], hydrogen[:, 0]

    b, c, _, _ = evaluate(rho, h)
    grid = 0.0005 * np.arange(-22, 23)
    r, z, ch3, atom = evaluate(*np.meshgrid(b + grid, np.maximum(0, c + grid)))
    return {
        "rho_A": r,
        "height_A": z,
        "CH3_eV": ch3.tolist(),
        "H_eV": atom.tolist(),
        "thresholds_eV": [(ch3 + atom).tolist(), (2 * ch3).tolist()],
    }


def parity(weights, folder, rounds=12, double=False):
    meta = json.loads((folder / "summary.json").read_text())
    with np.load(folder / "start.npz") as f, np.load(folder / "end.npz") as p:
        state = dict(f)
        end = dict(p)
    if fingerprint(state) != meta["input_sha256"] or fingerprint(end) != meta["output_sha256"]:
        raise ValueError("Data changed")
    order, sp, g, tag = layout(state)
    edge = meta["side_A"]
    # Deliberately exercise wrapping across faces, including for the tagged atoms.
    shifted = end["final_x"] + edge * np.random.default_rng(48).integers(
        -1, 2, size=state["x"].shape
    )
    positions = [state["x"][order], end["closest_x"][order], end["final_x"][order], shifted[order]]

    def samples(gpu):
        result = []
        for x in positions:
            _, force, _ = gpu.evaluate(x)
            result.append(
                (
                    gpu.trial_energy.copy(),
                    force.copy(),
                    gpu.tagged_energy.copy(),
                    gpu.nearest["r"].copy(),
                )
            )
        return result

    def measure(gpu):
        times = []
        for j in range(rounds):
            start = perf_counter()
            gpu.evaluate(positions[j % 3])
            times.append(perf_counter() - start)
        return times

    with Engine(weights, sp, edge, compress=True, memo=True) as fast:
        if fast.sha != meta["weights_sha256"]:
            raise ValueError("Wrong weights")
        fast.split_trials(g, periodic_tags=tag)
        result = samples(fast)
        with Engine(weights, sp, edge, compress=True, memo=False) as regular:
            regular.split_trials(g, periodic_tags=tag)
            ref = samples(regular)
            t0 = measure(regular)
            t1 = measure(fast)
            t1 += measure(fast)
            t0 += measure(regular)
        with Engine(weights, sp, edge, compress=True, memo=True) as shared:
            shared.split_trials(g, periodic_tags=tag, reuse=True)
            reused = samples(shared)
            t2 = measure(shared)
            t3 = measure(fast) + measure(fast)
            t2 += measure(shared)
    cache = np.max(
        [[np.max(np.abs(a - b)) for a, b in zip(row, orig)] for row, orig in zip(result, ref)],
        axis=0,
    )
    if np.any(cache > 1.0e-10):
        raise ArithmeticError(f"Cache failed parity: {cache}")
    reuse = np.max(
        [[np.max(np.abs(a - b)) for a, b in zip(row, orig)] for row, orig in zip(result, reused)],
        axis=0,
    )
    if np.any(reuse > 1.0e-10):
        raise ArithmeticError(f"Reuse failed parity: {reuse}")
    # Compare the new code to the original one-box periodic solver.
    tests = np.unique(
        np.r_[0, 1, np.argsort(end["closest_A"])[:12], np.argsort(end["closest_A"])[-4:]]
    )
    diff = np.zeros(4)
    errors = {}
    if double:
        from validate import reference

        cpu = reference(weights)
        double_diff = np.zeros((2, 2))
    for cell in tests:
        ids = g == cell
        sel = ids & tag
        with (
            Engine(weights, sp[ids], edge, compress=False) as check,
            Engine(weights, sp[sel], edge, compress=False) as core,
        ):
            for x, (e, f, sub, r) in zip(positions, result):
                solo, force, _ = check.evaluate(x[ids], always=True)
                if double:
                    ec, fc = cpu(sp[ids], x[ids] % edge, edge)
                    double_diff = np.maximum(
                        double_diff,
                        [
                            [np.max(abs(p - ec)), np.max(abs(q - fc))]
                            for p, q in [(solo, force), (e[:, cell], f[:, ids])]
                        ],
                    )
                d = x[sel, None] - x[ids & ~tag][None]
                d -= edge * np.rint(d / edge)
                nearest = np.min(np.linalg.norm(d, axis=-1), initial=R)
                subdiff = 0.0
                if nearest >= R:
                    subdiff = np.max(abs(core.evaluate(x[sel], always=True)[0] - sub[:, cell]))
                diff = np.maximum(
                    diff,
                    [
                        np.max(abs(e[:, cell] - solo)),
                        np.max(abs(f[:, ids] - force)),
                        subdiff,
                        abs(nearest - r[cell]),
                    ],
                )
    # Small vs large matrix shapes can take different binary32 MPS paths.
    # Use the original native/validate.py limits for single-precision vs CPU.
    if double:
        if np.any(double_diff > [5.0e-4, 0.002]):
            raise ArithmeticError(f"Double precision audit failed: {double_diff}")
        errors = dict(zip(("single", "batch"), double_diff.tolist()))
    if np.any(diff > [5e-4, 0.002, 5e-4, 1e-9]):
        raise ArithmeticError(f"Periodic grouping failed: {diff}")
    return {
        "input_sha256": meta["input_sha256"],
        "output_sha256": meta["output_sha256"],
        "weights_sha256": meta["weights_sha256"],
        "device": meta["device"],
        "atoms": len(sp),
        "snapshots": len(result),
        "individual_cells": state["ids"][tests].tolist(),
        "comparisons": ["cell_eV", "force_component_eV_A", "core_eV", "nearest_A"],
        "max_double_difference_eV_eV_A": errors,
        "max_cache_difference": cache.tolist(),
        "max_single_box_difference": diff.tolist(),
        "with_cache_s": t1,
        "without_cache_s": t0,
        "median_speedup": float(np.median(t0) / np.median(t1)),
        "with_reuse_s": t2,
        "without_reuse_s": t3,
        "median_reuse_speedup": float(np.median(t3) / np.median(t2)),
        "max_reuse_difference": reuse.tolist(),
        "median_atom_steps_per_s": float(len(sp) / np.median(t1)),
        "separated": references(weights),
    }


def detached(weights, folder):
    """Measure gas energy directly on CPU, independently of the total energy balance."""
    from validate import reference

    from bath import CONV, MASS
    from bath_report import read

    cpu = reference(weights)
    meta, state, end, _, _ = read(folder)
    box = meta["side_A"]
    events = (end["first"] > 0) & (end["last"] < meta["steps"])
    results = []
    for i in np.flatnonzero(events):
        group = state["group"] == i
        core = group & (state["mol"] < 0)
        gas = group & ~core
        samples = []
        for x, v in [(state["x"], state["v"]), (end["final_x"], end["final_v"])]:
            d = x[core, None] - x[None, gas]
            d -= box * np.rint(d / box)
            if np.min(np.linalg.norm(d, axis=2)) < R:
                raise ArithmeticError("Target is still interacting with the gas")
            row = []
            for sel in (core, gas):
                sp = state["sp"][sel]
                center = np.average(v[sel], axis=0, weights=MASS[sp]) if sel is core else 0.0
                ke = np.sum(MASS[sp, None] * (v[sel] - center) ** 2) / (2 * CONV)
                pe = cpu(sp, x[sel] % box, box)[0]
                row.append(float(pe.mean() + ke))
            samples.append(row)
        results.append(
            {
                "id": int(state["ids"][i]),
                "initial_final_pair_gas_eV": samples,
                "raw_loss_eV": samples[0][0] - samples[1][0],
                "gas_gain_eV": samples[1][1] - samples[0][1],
            }
        )
    return {"source": meta["output_sha256"], "complete": results}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--double", action="store_true")
    p.add_argument(
        "--detached",
        action="store_true",
        help="Check endpoint energy transfer on CPU double precision only",
    )
    a = p.parse_args()
    write(
        a.output,
        detached(a.weights, a.folder)
        if a.detached
        else parity(a.weights, a.folder, double=a.double),
    )
