"""Run one periodic, microcanonical gas parcel with all eight ANI-1xnr models."""

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from metal import CONV, HCNO, KB, MASS, Engine
from parcel import SCENARIOS, prepare
from restart import load_checkpoint, restore_monitor, save_checkpoint

RADII = np.array([0.31, 0.76, 0.71, 0.66])
SUM = RADII[None, :] + RADII[:, None]
MINIMUM = np.array(
    [
        [0.48, 0.60, 0.60, 0.60],
        [0.60, 0.70, 0.70, 0.70],
        [0.60, 0.70, 0.86, 0.70],
        [0.60, 0.70, 0.70, 0.89],
    ]
)


class Monitor:
    """Compare atom identities against the starting topology at *every* step."""

    def __init__(self, sp, ids, bonds, dt):
        self.sp, self.ids, self.dt = sp, ids, dt
        self.n = len(sp)
        self.bonds = bonds
        # A starting molecule is a star around atom zero in every template.
        # Compact pairing table also works for any other starting bond graph.
        degree = np.bincount(bonds.ravel(), minlength=len(sp))
        self.partners = np.full((len(sp), int(degree.max(initial=0))), -1, dtype=int)
        slot = np.zeros(len(sp), dtype=int)
        for u, v in bonds:
            self.partners[u, slot[u]] = v
            self.partners[v, slot[v]] = u
            slot[u] += 1
            slot[v] += 1
        self.closest = {}
        self.active, self.events = {}, []
        self.encounters = set()
        self.outside = None
        self.max_stretch = 0.0
        self.steps = 0

    def inspect(self, pairs, x, box, step):
        self.steps += 1
        i, j, r = pairs["i"], pairs["j"], pairs["r"]
        a, b = self.sp[i], self.sp[j]
        cross = self.ids[i] != self.ids[j]
        if cross.any():
            ii, jj = i[cross], j[cross]
            lo, hi = self.ids[ii], self.ids[jj]
            self.encounters.update(zip(np.minimum(lo, hi).tolist(), np.maximum(lo, hi).tolist()))
            for ai, bi, dist in zip(a[cross], b[cross], r[cross]):
                label = HCNO[ai] + HCNO[bi]
                self.closest[label] = min(self.closest.get(label, 2.5), float(dist))
        unsafe = r < MINIMUM[a, b]
        if unsafe.any():
            k = int(unsafe.argmax())
            self.outside = dict(
                step=step,
                i=int(i[k]),
                j=int(j[k]),
                r_A=float(r[k]),
                cutoff_A=float(MINIMUM[a[k], b[k]]),
            )
            return
        # Atoms from the same starting molecule can also form a new edge.
        ratio = r / SUM[a, b]
        near = ratio <= 1.35
        for column in self.partners.T:
            near &= column[i] != j
        u, v = self.bonds.T
        d = x[u] - x[v]
        d -= box * np.rint(d / box)
        stretch = np.sqrt(np.einsum("ij,ij->i", d, d)) / SUM[self.sp[u], self.sp[v]]
        self.max_stretch = max(self.max_stretch, float(stretch.max(initial=0.0)))
        live = {}
        for k in np.flatnonzero(near):
            pair = ("approach", int(i[k]), int(j[k]))
            if ratio[k] <= 1.20 or pair in self.active:
                live[pair] = (float(r[k]), float(ratio[k]))
        for k in np.flatnonzero(stretch >= 1.20):
            pair = ("stretch", int(u[k]), int(v[k]))
            if stretch[k] > 1.35 or pair in self.active:
                live[pair] = (
                    float(stretch[k] * SUM[self.sp[u[k]], self.sp[v[k]]]),
                    float(stretch[k]),
                )
        for pair in sorted(self.active.keys() - live.keys()):
            self.events.append(self.active[pair])
        for pair, (dist, rel) in live.items():
            kind, l, h = pair
            rec = self.active.setdefault(
                pair,
                dict(
                    kind=kind,
                    i=l,
                    j=h,
                    pair=HCNO[self.sp[l]] + HCNO[self.sp[h]],
                    intermolecular=bool(self.ids[l] != self.ids[h]),
                    start=step,
                    extreme_A=dist,
                    extreme_ratio=rel,
                ),
            )
            extreme = min if kind == "approach" else max
            rec.update(
                end=step,
                extreme_A=extreme(rec["extreme_A"], dist),
                extreme_ratio=extreme(rec["extreme_ratio"], rel),
                duration_fs=(step - rec["start"]) * self.dt,
            )
        self.active = {k: self.active[k] for k in live}

    def report(self):
        events = self.events + list(self.active.values())
        return dict(
            checked_frames=self.steps,
            distinct_molecule_pairs_under_2p5_A=len(self.encounters),
            closest_cross_A=self.closest,
            max_original_length_over_radii_sum=self.max_stretch,
            events=events,
            persistent_approaches=sum(
                e["kind"] == "approach" and e["duration_fs"] >= 50 for e in events
            ),
            persistent_stretches=sum(
                e["kind"] == "stretch" and e["duration_fs"] >= 50 for e in events
            ),
            outside_guard=self.outside,
        )


def fingerprint(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(a.tobytes())
    return h.hexdigest()


def simulate(
    weights,
    out,
    scenario,
    molecules,
    steps,
    dt,
    seed,
    rebuild=False,
    save=False,
    dense=False,
    thermal=False,
    h2_fci=False,
    memo=False,
    tile=16384,
    checkpoint=0,
    resume=None,
):
    if checkpoint < 0:
        raise ValueError("Expected a nonnegative checkpoint interval")
    first = 0
    prefix = b""
    if resume is not None:
        saved, prefix, state, x, v, force = load_checkpoint(resume)
        meta = saved["meta"]
        first = saved["step"] + 1
        if steps < first:
            raise ValueError("Specify a total step count beyond the checkpoint")
        tile = meta["tile_rows"]
        memo = meta["nitrogen_cache"]
        dense = not meta["dimer_compression"]
        rebuild = meta["always_rebuild"]
        molecules = meta["molecules"]
        dt = meta["dt_fs"]
    if memo and dense:
        raise ValueError("Radius reuse requires isolated dimer symmetry")
    if steps < 1 or not 0 < dt <= 0.25:
        raise ValueError("Use a positive step count and a timestep up to 0.25 fs")
    out.mkdir(parents=True, exist_ok=False)
    if not first:
        meta, state = prepare(scenario, molecules, seed, thermal, h2_fci)
        x, v = state["x"], state["v"]
        force = np.zeros_like(x)
    sp, ids = state["species"], state["molecule"]
    mass = MASS[sp, None]
    molmass = np.bincount(ids, weights=mass[:, 0])[:, None]
    inv = 0.5 * dt * CONV / mass
    box = meta["box_A"]
    mon = Monitor(sp, ids, state["bonds"], dt)
    meta.update(
        dt_fs=dt,
        nitrogen_cache=memo,
        tile_rows=tile,
        planned_steps=steps,
        force_members=8,
        always_rebuild=rebuild,
        dimer_compression=not dense,
        initial_sha256=fingerprint(sp, ids, state["x"], state["v"]),
        checkpoint_interval=checkpoint,
    )
    print(
        json.dumps({k: meta[k] for k in ("scenario", "molecules", "atoms", "counts", "box_A")}),
        flush=True,
    )
    np.savez_compressed(out / "initial.npz", **state)
    if first:
        (out / "trace.csv").write_bytes(prefix)
        restore_monitor(mon, saved["monitor"])
        meta["resumed_steps"] = meta.get("resumed_steps", []) + [first - 1]
    interval = max(1, round(10 / dt))
    peak_drift = peak_spread = peak_momentum = gpu_s = 0.0
    peak_atom = peak_step = 0
    max_inter = 0
    sizes = np.bincount(ids)
    intra = int((sizes * (sizes - 1)).sum() // 2)
    hits = 0
    prior_elapsed = 0.0
    prior_rebuilds = 0
    if first:
        stats = saved["stats"]
        prior_elapsed, prior_rebuilds = stats["elapsed"], stats["rebuilds"]
        peak_drift, peak_spread, peak_momentum, gpu_s = stats["peaks"]
        peak_atom, peak_step, max_inter, hits = stats["counts"]
        initial_k, initial_e = stats["energy"]
    start = time.perf_counter()
    with (
        Engine(weights, sp, box, compress=not dense, memo=memo, tile=tile) as eng,
        (out / "trace.csv").open("a" if first else "w") as log,
    ):
        if first and (eng.sha != meta["weights_sha256"] or eng.device != meta["device"]):
            raise ValueError("Require the same force models and device as the checkpoint")
        meta.update(
            device=eng.device,
            weights_sha256=eng.sha,
            engine_setup_s=meta.get("engine_setup_s", 0.0) + time.perf_counter() - start,
        )
        writer = csv.writer(log, lineterminator="\n")
        if not first:
            writer.writerow(
                [
                    "step",
                    "fs",
                    "potential_offset_eV",
                    "kinetic_eV",
                    "drift_eV_atom",
                    "translation_K",
                    "maximum_force_spread_eV_A",
                    "cross_edges_lower_bound",
                ]
            )
        tic = time.perf_counter()
        for step in range(first, steps + 1):
            if step:
                v += inv * force
                x += dt * v
            energies, forces, pairs = eng.evaluate(x, always=rebuild)
            if not step:
                # Leave compilation, allocation and the first force evaluation out of timings.
                tic = time.perf_counter()
            else:
                gpu_s += eng.timing[0]
            hits += int(eng.timing[4])
            force = forces.mean(axis=0)
            if step:
                v += inv * force
            mon.inspect(pairs, x, box, step)
            # 1-sigma spread of the force vector, max over atoms. Diagnostic only.
            dev = forces - force
            spread2 = np.einsum("kij,kij->i", dev, dev) / len(forces)
            index = int(spread2.argmax())
            spread = float(np.sqrt(spread2[index]))
            if spread > peak_spread:
                peak_spread, peak_atom, peak_step = spread, index, step
            potential = float(energies.mean())
            kinetic = 0.5 * float(np.einsum("ij,ij,i->", v, v, mass[:, 0])) / CONV
            if not step:
                initial_k, initial_e = kinetic, kinetic + potential
            delta = kinetic + potential - initial_e
            peak_drift = max(peak_drift, abs(delta))
            momentum = np.einsum("ij,i->j", v, mass[:, 0])
            peak_momentum = max(float(np.linalg.norm(momentum)), peak_momentum)
            # A molecule of m atoms accounts for at most m*(m-1)/2 internal pairs.
            inter = max(0, int(eng.timing[1] / 2) - intra)
            max_inter = max(max_inter, inter)
            if step % interval == 0 or step == steps or mon.outside or mon.active:
                com = (
                    np.stack([np.bincount(ids, weights=z) for z in (mass * v).T], axis=1) / molmass
                )
                temperature = float((molmass * com**2).sum() / (3 * KB * CONV * (molecules - 1)))
                writer.writerow(
                    [
                        step,
                        step * dt,
                        potential,
                        kinetic,
                        delta / len(sp),
                        temperature,
                        spread,
                        inter,
                    ]
                )
                log.flush()
                # A hydrogen stretch can oscillate repeatedly. Keep the log
                # at full resolution and avoid writing the entire box each step.
                new_edge = any(
                    e["kind"] == "approach"
                    and (e["start"] == step or 50 <= e["duration_fs"] < 50 + dt)
                    for e in mon.active.values()
                )
                if (save and step % interval == 0) or new_edge or mon.outside:
                    np.savez_compressed(out / f"frame_{step:07d}.npz", x=x, v=v)
            if mon.outside:
                break
            if checkpoint and (step == steps or (step and step % checkpoint == 0)):
                log.flush()
                stats = dict(
                    elapsed=prior_elapsed + time.perf_counter() - tic,
                    rebuilds=prior_rebuilds + int(eng.timing[2]),
                    peaks=[peak_drift, peak_spread, peak_momentum, float(gpu_s)],
                    counts=[peak_atom, peak_step, max_inter, hits],
                    energy=[initial_k, initial_e],
                )
                save_checkpoint(out, meta, mon, step, stats, x, v, force)
        elapsed = prior_elapsed + time.perf_counter() - tic
        meta.update(
            steps=step,
            duration_fs=step * dt,
            final_sha256=fingerprint(sp, ids, x, v),
            maximum_abs_energy_drift_eV_atom=peak_drift / len(sp),
            max_drift_over_initial_kinetic=peak_drift / initial_k,
            maximum_momentum_u_A_fs=peak_momentum,
            peak_force_spread_eV_A=peak_spread,
            spread_peak_atom=peak_atom,
            spread_peak_step=peak_step,
            peak_cross_edges_lower_bound=max_inter,
            rebuilds=prior_rebuilds + int(eng.timing[2]),
            elapsed_s=elapsed,
            cached_pair_evaluations=hits,
            gpu_s=float(gpu_s),
            atom_steps_s=step * len(sp) / elapsed,
            **mon.report(),
        )
    np.savez_compressed(out / "end.npz", x=x, v=v)
    (out / "summary.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    print(
        {
            k: meta[k]
            for k in (
                "duration_fs",
                "atom_steps_s",
                "maximum_abs_energy_drift_eV_atom",
                "peak_force_spread_eV_A",
                "closest_cross_A",
                "persistent_approaches",
                "outside_guard",
            )
        },
        flush=True,
    )
    if mon.outside:
        raise ArithmeticError("Trajectory outside short-range guard. See summary.json.")
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("out", type=Path)
    source = p.add_mutually_exclusive_group()
    source.add_argument(
        "--resume",
        type=Path,
        help="Previous run folder. Restore conditions, solver and monitor. --steps is the new total.",
    )
    p.add_argument(
        "--checkpoint",
        type=int,
        default=0,
        metavar="STEPS",
        help="Atomically save a restart point every STEPS and at completion",
    )
    source.add_argument("--scenario", choices=SCENARIOS, default="impulse")
    source.add_argument(
        "--cell", type=Path, help="Exported planet.py population, sampled at local temperature"
    )
    p.add_argument("--molecules", type=int, default=512)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--dt", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=417)
    p.add_argument("--rebuild", action="store_true")
    p.add_argument("--dense", action="store_true", help="Disable isolated dimer symmetry")
    p.add_argument("--thermal", action="store_true", help="Sample local classical harmonic modes")
    p.add_argument(
        "--h2-fci", action="store_true", help="Use an electronic H2 energy curve with --thermal"
    )
    p.add_argument(
        "--memo",
        action="store_true",
        help="Reuse exact binary32 radial network results for isolated N-N pairs",
    )
    p.add_argument(
        "--tile",
        type=int,
        default=16384,
        choices=[1024, 2048, 4096, 8192, 16384, 32768],
        help="Maximum GPU matrix rows per block",
    )
    p.add_argument("--save", action="store_true")
    options = vars(p.parse_args())
    sampled = options.pop("cell")
    if sampled is not None:
        options["scenario"] = sampled
    simulate(**options)
