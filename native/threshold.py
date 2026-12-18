"""Is the classical energy above that of separated neutral radical fragments?"""

import argparse
import json
from pathlib import Path

import numpy as np
import pyscf
from pyscf import gto, scf
from pyscf.lo.orth import vec_lowdin
from scipy.linalg import block_diag
from scipy.optimize import minimize_scalar

from quantum import EV, solve
from scatter import load
from metal import MASS, CONV

BASIS = "6-31g*"


def methyl(radius):
    a = np.arange(3) * (2 * np.pi / 3)
    return np.vstack(
        [np.zeros((1, 3)), radius * np.column_stack((np.cos(a), np.sin(a), np.zeros(3)))]
    )


def radical(symbols, x):
    mol = gto.M(atom=list(zip(symbols, x)), spin=1, basis=BASIS, verbose=0)
    h = scf.ROHF(mol)
    h.conv_tol = 1.0e-11
    h.chkfile = None
    h.kernel()
    if not h.converged:
        raise ArithmeticError("Isolated radical did not converge")
    return h


def energy(symbols, x):
    return float(radical(symbols, x).e_tot)


def neutral(mol, x, sym):
    a = radical("CHHH", x[:4])
    b = radical(sym, x[4:])
    occ = np.concatenate([a.mo_occ, b.mo_occ])
    coeff = block_diag(a.mo_coeff, b.mo_coeff)[:, np.argsort(-occ, kind="stable")]
    mo = vec_lowdin(coeff, mol.intor_symmetric("int1e_ovlp"))
    ci = np.array([[0.0, 1.0], [1.0, 0.0]]) / np.sqrt(2.0)
    return solve(mol, (mol, mo, ci))


def entrance(sym, x, v, mass):
    mol = gto.M(atom=list(zip("CHHH" + sym, x)), spin=0, basis=BASIS, verbose=0)
    default = solve(mol)[0]
    fragments = neutral(mol, x, sym)[0]
    return dict(
        ordinary_Eh=float(default.e_tot),
        neutral_guess_Eh=float(fragments.e_tot),
        kinetic_eV=float(np.sum(mass[:, None] * v * v) / (2 * CONV)),
    )


def threshold(root):
    # Only the isolated fragment reference is varied, never a trajectory frame.
    result = minimize_scalar(
        lambda r: energy("CHHH", methyl(r)),
        bounds=(0.85, 1.3),
        method="bounded",
        options=dict(xatol=1e-7),
    )
    if not result.success or not 0.95 < result.x < 1.2:
        raise ArithmeticError("Could not find planar methyl reference")
    a = methyl(result.x)
    h = energy("H", np.zeros((1, 3)))
    ref = dict(
        basis=BASIS,
        pyscf=pyscf.__version__,
        CH_A=float(result.x),
        methyl_Eh=float(result.fun),
        hydrogen_Eh=h,
        channels={},
    )
    for key, b, sym, e in (("h", np.zeros((1, 3)), "H", h), ("cc", a, "CHHH", result.fun)):
        points = np.vstack([a, b + np.array([0.0, 0.0, 18.0])])
        mol = gto.M(atom=list(zip("CHHH" + sym, points)), spin=0, basis=BASIS, verbose=0)
        ordinary = solve(mol)[0]
        mc, s2, _ = neutral(mol, points, sym)
        launch = json.loads((root / "cc_start.json").read_text())
        _, data = load(root / "incoming", "hydrogen" if key == "h" else "methyl")
        i = launch["trial"] if key == "cc" else int(np.flatnonzero(data["impact_A"] <= 1.5)[0])
        mass = MASS[data["sp"]]
        first = entrance(sym, data["x"][i], data["v"][i], mass)
        actual = (
            first
            if key == "h"
            else entrance(sym, np.array(launch["x"]), np.array(launch["v"]), mass)
        )

        def excess(row):
            return (row["ordinary_Eh"] - result.fun - e) * EV + row["kinetic_eV"]

        if abs(mc.e_tot - result.fun - e) * EV > 1e-3:
            raise ArithmeticError("Separated reference mismatch")
        ref["channels"][key] = dict(
            distance_A=18.0,
            ordinary_guess_Eh=float(ordinary.e_tot),
            casscf_Eh=float(mc.e_tot),
            incoming=first,
            launch=actual,
            trial=i,
            launch_excess_eV=excess(actual),
            incoming_excess_eV=excess(first),
            switch_offset_eV=excess(actual) - excess(first),
            separate_Eh=float(result.fun + e),
            difference_eV=float((mc.e_tot - result.fun - e) * EV),
            S2=s2,
        )
    return ref


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--root", type=Path, default=Path("evidence/encounters"))
    a = p.parse_args()
    record = threshold(a.root)
    print(record)
    a.out.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
