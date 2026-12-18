"""Isolated electronic checks on all close pairs from a reproducible full gas replay."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyscf
from pyscf import gto

from correlated import single
from fock import Fock, uhf
from quantum import indices
from replay_contacts import extracted


def audit(folder, trace, out):
    result = dict(pyscf=pyscf.__version__, basis="6-31g*", correlated_basis="cc-pVDZ", pairs=[])
    with Fock() as gpu:
        for pair, positions in extracted(folder, trace):
            i, j = pair["atoms"]
            n = pair["first_size"]
            symbols = pair["species"]
            frames = []
            for k in sorted({0, pair["step"], len(positions) - 1}):
                x = positions[k]
                m = gto.M(atom=list(zip(symbols, x)), basis=result["basis"], spin=0, verbose=0)
                frame = dict(
                    step=k,
                    time_fs=k * pair["dt_fs"],
                    x_A=x.tolist(),
                    r_A=float(np.linalg.norm(x[i] - x[j])),
                )
                try:
                    mf, check = uhf(m, gpu)
                    w = indices(m, mf.make_rdm1())
                    frame["uhf"] = dict(
                        **check,
                        energy_Eh=float(mf.e_tot),
                        S2=float(mf.spin_square()[0]),
                        paired_W=float(w[i, j]),
                        max_cross_W=float(w[:n, n:].max()),
                    )
                except ArithmeticError as exc:
                    frame["uhf_failure"] = str(exc)
                if k == pair["step"]:
                    try:
                        frame["correlated"] = single(
                            symbols, x, 0, (i, j), result["correlated_basis"]
                        )
                    except ArithmeticError as exc:
                        frame["failure"] = str(exc)
                frames.append(frame)
            print(
                pair["molecules"],
                pair["reactants"],
                pair["time_fs"],
                pair["minimum_A"],
                [f.get("uhf", {}).get("max_cross_W") for f in frames],
                flush=True,
            )
            pair["frames"] = frames
            result["pairs"].append(pair)
        result.update(builds=gpu.calls, device=gpu.device)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "trace", "out"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    audit(a.folder, a.trace, a.out)
