"""Independently check analytic isolated-methyl forces against energy differences."""

import argparse
from pathlib import Path

import numpy as np

from flex_fit import from_lines
from flex_structure import energy
from pivot_fit import ROOT, save


def check():
    records = []
    for role, step in [("train", 24), ("test", 8)]:
        for r in from_lines(ROOT / f"monomers_{role}.jsonl")[::step]:
            x = np.array(r["xyz_A"])
            f = np.array(r["ump2_force_eV_A"])
            i, j = np.unravel_index(abs(f).argmax(), f.shape)
            h = 0.0001
            dx = np.zeros_like(x)
            dx[i, j] = h
            left, right = energy(x - dx), energy(x + dx)
            fd = (left - right) / (2 * h)
            records.append(
                {
                    "id": r["id"],
                    "atom": int(i),
                    "axis": int(j),
                    "minus_eV": left,
                    "plus_eV": right,
                    "step_A": h,
                    "analytic_eV_A": f[i, j],
                    "central_eV_A": fd,
                    "error_eV_A": fd - f[i, j],
                }
            )
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    data = check()
    save(a.out, data)
    print(len(data), max(abs(r["error_eV_A"]) for r in data))
