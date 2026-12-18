"""Recover the last untouched incident frame before the first sampled 3 Å C–C pass."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scatter import load


def gate(frames, cutoff=3.0):
    # Stop scanning before outcomes are known. Ties go to the lowest trial id.
    for step, frame in enumerate(frames):
        if not np.any(frame):
            # End of the written prefix in a memory-mapped array.
            break
        r = np.linalg.norm(frame[0, :, 0] - frame[0, :, 4], axis=1)
        ids = np.flatnonzero(np.isfinite(r) & (r > 0) & (r <= cutoff))
        if len(ids):
            if step == 0:
                raise ValueError("Trial starts inside entrance surface")
            return step - 1, int(ids[0])
    return None


def export(incoming, trace, out):
    meta, d = load(incoming, "methyl")
    a = np.load(trace, mmap_mode="r", allow_pickle=False)
    if a.shape[1:] != (2, meta["trials"], 8, 3) or not (
        np.array_equal(a[0, 0], d["x"]) and np.array_equal(a[0, 1], d["v"])
    ):
        raise ValueError("Inconsistent trajectory")
    result = gate(a)
    if result is None:
        print("No crossing")
        return
    k, i = result
    state = a[k, :, i]
    if not np.isfinite(state).all():
        raise ValueError("Invalid frame")
    config = dict(
        trial=i,
        incoming=meta["state_sha256"],
        time_fs=2 * k,
        frame=k,
        radius_A=3.0,
        next_distance_A=float(np.linalg.norm(a[k + 1, 0, i, 0] - a[k + 1, 0, i, 4])),
        sha256=hashlib.sha256(state.tobytes()).hexdigest(),
    )
    out.write_text(
        json.dumps(
            dict(**config, x=state[0].tolist(), v=state[1].tolist()), allow_nan=False, indent=2
        )
        + "\n"
    )
    print(config)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("incoming", type=Path)
    p.add_argument("trace", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    export(args.incoming, args.trace, args.out)
