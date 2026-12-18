"""Check final H2 relative energies against separated H atoms in the same basis."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from pyscf import gto, scf
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree

from metal import CONV, MASS
from run import fingerprint


def endpoint(run):
    d = json.loads((run / "summary.json").read_text())
    table = Path(__file__).parent / "inputs/h2.json"
    if d["h2_curve_sha256"] != hashlib.sha256(table.read_bytes()).hexdigest():
        raise ValueError("H2 curve mismatch")
    curve = json.loads(table.read_text())
    hydrogen = gto.M(atom=[("H", (0, 0, 0))], basis=curve["basis"], spin=1, verbose=0)
    atom = scf.UHF(hydrogen).run(conv_tol=1.0e-12)
    if not atom.converged:
        raise ArithmeticError("Atomic reference failed")
    dissociation = 2 * float(atom.e_tot)
    energy = CubicSpline(curve["distance_A"], curve["energy_Eh"], extrapolate=False)
    with np.load(run / "initial.npz") as init:
        sp, ids, names = init["species"], init["molecule"], init["names"]
    with np.load(run / "end.npz") as final:
        x, v = final["x"], final["v"]
    if fingerprint(sp, ids, x, v) != d["final_sha256"]:
        raise ValueError("Final frame mismatch")
    box = d["box_A"]
    tree = cKDTree(x % box, boxsize=box)
    pairs = []
    for item in d["events"]:
        if item["kind"] != "stretch" or item["duration_fs"] < 50 or item["pair"] != "HH":
            continue
        i, j = item["i"], item["j"]
        if ids[i] != ids[j] or names[ids[i]] != "H2" or item["end"] != d["steps"]:
            raise ValueError("Expected a persistent starting H2 stretch at the final frame")
        r = x[i] - x[j]
        r = float(np.linalg.norm(r - box * np.rint(r / box)))
        relative = float(0.5 * (MASS[0] / 2) * np.sum((v[i] - v[j]) ** 2) / CONV)
        pot = float(energy(r) - dissociation) * 27.211386245988
        nearby = set()
        for k in [i, j]:
            nearby.update(tree.query_ball_point(x[k] % box, 5.2))
        pairs.append(
            dict(
                i=i,
                j=j,
                final_A=r,
                relative_kinetic_eV=relative,
                electronic_eV=pot,
                total_eV=relative + pot,
                started_at_zero=item["start"] == 0,
                neighbors_within_cutoff=len(nearby - {i, j}),
            )
        )
    return dict(
        basis=curve["basis"],
        separated_atoms_Eh=dissociation,
        pairs=len(pairs),
        negative_relative_energy=sum(p["total_eV"] < 0 for p in pairs),
        isolated=sum(p["neighbors_within_cutoff"] == 0 for p in pairs),
        stretched_initially=sum(p["started_at_zero"] for p in pairs),
        max_final_A=max(p["final_A"] for p in pairs),
        least_bound_eV=max(p["total_eV"] for p in pairs),
        records=pairs,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    result = endpoint(args.run)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print({k: v for k, v in result.items() if k != "records"})
