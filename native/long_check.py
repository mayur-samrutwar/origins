"""Validate the new tiled and cached force path and compare saved continuations."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from metal import Engine
from restart import load_checkpoint


def compare_forces(weights):
    # A diagnostic, not a trajectory. Isolated and interacting N-N pairs
    # straddle cache limits, periodic boundaries, and matrix block edges.
    m = 24
    n = m**3
    cells = np.indices((m, m, m)).reshape(3, n).T.astype(float) * 16
    rng = np.random.default_rng(123)
    unit = rng.normal(size=(n, 3))
    unit /= np.linalg.norm(unit, axis=1)[:, None]
    lengths = rng.uniform(1.015, 1.18, n)
    lengths[:6] = [1.03999999, 1.04, 1.04000001, 1.15999999, 1.16, 1.16000001]
    species = np.repeat([0, 2], [n, 2 * n])
    L = 16.0 * m

    def positions(d):
        return np.vstack((cells + [0.0, 0.0, d], cells, cells + unit * lengths[:, None])) % L

    distances = [7.0, 5.21, 5.199, 4.0, 2.91, 5.21, 7.0]
    reference = []
    with Engine(weights, species, L, compress=False, tile=32768) as direct:
        for d in distances:
            reference.append(tuple(x.copy() for x in direct.evaluate(positions(d), always=True)))
    max_e = max_f = 0.0
    hits = []
    with Engine(weights, species, L, memo=True, tile=4096) as fast:
        for d, (er, fr, cr) in zip(distances, reference):
            e, f, c = fast.evaluate(positions(d))
            if not np.array_equal(c, cr):
                raise ArithmeticError("Contact list mismatch")
            max_e = max(max_e, float(abs(e - er).max()))
            max_f = max(max_f, float(abs(f - fr).max()))
            hits.append(int(fast.timing[4]))
    if max_f or max_e or not hits[0] or hits[2] or hits[0] != hits[-1]:
        raise ArithmeticError(
            f"Unexpected forces/energies/cache transitions {max_e}, {max_f}, {hits}"
        )
    return dict(
        atoms=len(species),
        geometries=len(distances),
        members=8,
        tile_rows=4096,
        diagnostic_displacements_A=distances,
        eligible_pairs=hits,
        max_abs_energy_difference_eV=max_e,
        max_abs_force_difference_eV_A=max_f,
        identical_contacts=True,
        device=fast.device,
    )


def replay(folder, original):
    a = json.loads((folder / "summary.json").read_text())
    b = json.loads((original / "summary.json").read_text())
    for k in (
        "initial_sha256",
        "final_sha256",
        "steps",
        "dt_fs",
        "counts",
        "weights_sha256",
        "events",
        "closest_cross_A",
        "checked_frames",
        "outside_guard",
        "maximum_abs_energy_drift_eV_atom",
    ):
        if a[k] != b[k]:
            raise ArithmeticError("Replay mismatch in " + k)
    trace = (folder / "trace.csv").read_bytes()
    if trace != (original / "trace.csv").read_bytes():
        raise ArithmeticError("Different traces")
    return dict(
        steps=a["steps"],
        atoms=a["atoms"],
        initial_sha256=a["initial_sha256"],
        final_sha256=a["final_sha256"],
        trace_sha256=hashlib.sha256(trace).hexdigest(),
        previous_s=b["elapsed_s"],
        cached_s=a["elapsed_s"],
        setup_s=a["engine_setup_s"],
        cached_pair_evaluations=a["cached_pair_evaluations"],
    )


def verify_endpoints(weights, folder):
    """Check saved trajectory energies and force with every atom evaluated explicitly."""
    record, trace, state, x, _, force = load_checkpoint(folder)
    meta = record["meta"]
    rows = list(csv.DictReader(trace.decode().splitlines()))
    if int(rows[0]["step"]) or int(rows[-1]["step"]) != record["step"]:
        raise ValueError("Require a sampled trace at both endpoints")
    positions = (state["x"], x)
    reference = []
    with Engine(weights, state["species"], meta["box_A"], compress=False, memo=False) as full:
        if full.sha != meta["weights_sha256"]:
            raise ValueError("Changed force models")
        for xyz in positions:
            reference.append(tuple(r.copy() for r in full.evaluate(xyz, always=True)))
    checks = []
    with Engine(
        weights, state["species"], meta["box_A"], memo=True, tile=meta["tile_rows"]
    ) as fast:
        for xyz, (er, fr, cr), row in zip(positions, reference, (rows[0], rows[-1])):
            e, f, c = fast.evaluate(xyz, always=True)
            checks.append(
                dict(
                    step=int(row["step"]),
                    cached_pairs=int(fast.timing[4]),
                    identical_contacts=np.array_equal(c, cr),
                    max_abs_energy_difference_eV=float(abs(e - er).max()),
                    max_abs_force_difference_eV_A=float(abs(f - fr).max()),
                    trace_energy_difference_eV=abs(
                        float(er.mean()) - float(row["potential_offset_eV"])
                    ),
                )
            )
    return dict(
        atoms=len(x),
        members=full.m,
        device=full.device,
        weights_sha256=full.sha,
        checkpoint_force_difference_eV_A=float(abs(reference[-1][1].mean(axis=0) - force).max()),
        comparisons=checks,
    )


def continuation(original, restarted):
    a = load_checkpoint(original)
    b = load_checkpoint(restarted)
    if a[0]["step"] != b[0]["step"] or a[0]["monitor"] != b[0]["monitor"] or a[1] != b[1]:
        raise ArithmeticError("Different clock or contact history")
    if any(not np.array_equal(u, v) for u, v in zip(a[3:], b[3:])):
        raise ArithmeticError("Different continuation")
    return dict(
        last_step=a[0]["step"],
        resumed_at=b[0]["meta"]["resumed_steps"][-1],
        atoms=a[0]["meta"]["atoms"],
        x_v_force_sha256=a[0]["state_sha256"],
        trace_sha256=a[0]["trace_sha256"],
        equal_monitor=True,
        encounters=len(a[0]["monitor"]["encounters"]),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("weights", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--replay", type=Path)
    ap.add_argument("--endpoints", type=Path)
    ap.add_argument("--checkpoints", nargs=2, type=Path)
    args = ap.parse_args()
    data = {"force_comparison": compare_forces(args.weights)}
    if args.endpoints:
        data["endpoints"] = verify_endpoints(args.weights, args.endpoints)
    if args.replay:
        data["replay"] = replay(args.replay, Path("evidence/planet/large-gpu"))
    if args.checkpoints:
        data["restart"] = continuation(*args.checkpoints)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(data)
