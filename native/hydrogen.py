"""A two-electron reference potential and classical H2 radial distribution."""

import argparse
import json
from pathlib import Path

import numpy as np

from metal import KB


def curve():
    from pyscf import fci, gto, scf

    distances = np.arange(18, 251) / 100.0
    energy = []
    for r in distances:
        mol = gto.M(atom=[("H", (0, 0, 0)), ("H", (r, 0, 0))], basis="cc-pvtz", verbose=0)
        mf = scf.RHF(mol).run(conv_tol=1.0e-11)
        solver = fci.FCI(mf, singlet=True)
        e, _ = solver.kernel()
        if not mf.converged or not solver.converged:
            raise ArithmeticError(f"Electronic convergence failed at {r} angstrom")
        energy.append(float(e))
    return dict(
        method="singlet FCI", basis="cc-pVTZ", distance_A=distances.tolist(), energy_Eh=energy
    )


def sample_radius(uniform, temperature, table, limit=2.5, step=1):
    """Conditioned on an initial H2 molecule. The MD force never uses this table."""
    from scipy.interpolate import CubicSpline

    r = np.array(table["distance_A"])[::step]
    e = np.array(table["energy_Eh"])[::step]
    if not 0 < temperature <= 3500 or limit > r[-1] or limit < 1.5:
        raise ValueError("Unsupported initial hydrogen state")
    x = np.linspace(r[0], limit, 50001)
    v = CubicSpline(r, e)(x)
    probability = x**2 * np.exp(-(v - v.min()) * 27.211386245988 / (KB * temperature))
    cdf = np.r_[0, np.cumsum(0.5 * (probability[1:] + probability[:-1]))]
    return np.interp(uniform, cdf / cdf[-1], x)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.write_text(json.dumps(curve(), indent=2, allow_nan=False) + "\n")
