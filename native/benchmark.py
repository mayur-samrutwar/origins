"""A/B test full and symmetry-reduced GPU evaluations on identical coordinates."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from metal import Engine
from parcel import prepare


def benchmark(weights, n, frames=16):
    meta, state = prepare("cooling", n, 417)
    x, v, sp = state["x"], state["v"], state["species"]
    box = meta["box_A"]
    # Diagnostic displacements exercise crossings and neighbor-list rebuilds.
    # This is a kernel benchmark, not a dynamical trajectory.
    positions = [x + v * (0.8 * j) for j in range(frames)]
    records, timing = [], {"full": [], "symmetry": []}
    max_e = max_f = 0.0
    with Engine(weights, sp, box) as engine:
        for block, name in enumerate(["full", "symmetry", "symmetry", "full"]):
            engine.lib.metal_compress(engine.obj, int(name == "symmetry"))
            engine.evaluate(x, always=True)
            dt = 0.0
            for j, q in enumerate(positions):
                tic = time.perf_counter()
                e, f, contacts = engine.evaluate(q)
                dt += time.perf_counter() - tic
                if block == 0:
                    records.append((e.copy(), f.copy(), contacts.copy()))
                else:
                    ref_e, ref_f, ref_pairs = records[j]
                    max_e = max(max_e, float(np.max(np.abs(e - ref_e))))
                    max_f = max(max_f, float(np.max(np.abs(f - ref_f))))
                    if not np.array_equal(ref_pairs, contacts):
                        raise AssertionError("Contact lists differ")
            timing[name].append(dt / frames)
        # An exhaustive rebuild at each sampled geometry provides another check.
        for j in range(0, frames, 4):
            e, f, contacts = engine.evaluate(positions[j], always=True)
            ref_e, ref_f, ref_pairs = records[j]
            max_e = max(max_e, float(np.max(np.abs(e - ref_e))))
            max_f = max(max_f, float(np.max(np.abs(f - ref_f))))
            if not np.array_equal(contacts, ref_pairs):
                raise AssertionError("Rebuilt contact list differs")
    if max_e > 1.0e-4 or max_f > 1.0e-5:
        raise AssertionError(f"Symmetry error {max_e}, {max_f}")
    return dict(
        device=engine.device,
        molecules=n,
        atoms=len(sp),
        frames=frames,
        maximum_energy_difference_eV=max_e,
        maximum_force_difference_eV_A=max_f,
        seconds_per_evaluation=timing,
        speedup=sum(timing["full"]) / sum(timing["symmetry"]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    results = [benchmark(args.weights, n) for n in (1024, 8192, 32768)]
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(results)
