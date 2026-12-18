"""Pack two real frames for the public display. No position interpolation."""

import argparse
import base64
import hashlib
import json
from pathlib import Path

import numpy as np

from run import fingerprint


def encode(a, dtype):
    return base64.b64encode(a.astype(dtype).tobytes()).decode("ascii")


def pack(run):
    d = json.loads((run / "summary.json").read_text())
    if (
        d["steps"] != d["planned_steps"]
        or d["checked_frames"] != d["steps"] + 1
        or d["outside_guard"] is not None
    ):
        raise ValueError("Expected a complete trajectory with all frames checked")
    with np.load(run / "initial.npz") as start:
        sp, ids, names = start["species"], start["molecule"], start["names"]
        pos = [start["x"]]
        if fingerprint(sp, ids, pos[0], start["v"]) != d["initial_sha256"]:
            raise ValueError("Initial frame mismatch")
    with np.load(run / "end.npz") as end:
        pos.append(end["x"])
        if fingerprint(sp, ids, pos[-1], end["v"]) != d["final_sha256"]:
            raise ValueError("Final frame mismatch")
    tags = list(d["counts"])
    if (
        len(names) >= 65536
        or len(names) != d["molecules"]
        or len(sp) != d["atoms"]
        or np.any((ids < 0) | (ids >= len(names)))
        or any(int((names == k).sum()) != d["counts"][k] for k in tags)
    ):
        raise ValueError("Molecule index mismatch")
    box = d["box_A"]
    fractions = np.asarray(pos) % box / box
    q = np.floor(fractions * 65536)
    errors = abs((q + 0.5) / 65536 - fractions) * box
    return dict(
        length_A=box,
        atoms=len(sp),
        molecules=len(names),
        fs=d["duration_fs"],
        encounters=d["distinct_molecule_pairs_under_2p5_A"],
        candidates=d["persistent_approaches"],
        species=tags,
        counts=d["counts"],
        max_quantization_A=float(errors.max()),
        initial_sha256=d["initial_sha256"],
        final_sha256=d["final_sha256"],
        element=encode(sp, "u1"),
        group=encode(ids, "<u2"),
        gas=encode(np.array([tags.index(k) for k in names]), "u1"),
        xyz=encode(q, "<u2"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.write_text(json.dumps(pack(a.run), separators=(",", ":")) + "\n")
    print(hashlib.sha256(a.out.read_bytes()).hexdigest())
