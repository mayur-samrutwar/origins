"""Compare the net force on the actual gas partner at each audited geometry."""

import argparse
import json
from pathlib import Path

import numpy as np

from bath import MASS, digest, write
from native.metal import HCNO

HARTREE_PER_BOHR = 27.211386245988 / 0.529177210903


def gradients(case, energy_only=False):
    """Conventional all-electron MP2. Include derivatives at ghost basis centres."""
    from pyscf import gto, mp, scf

    n = case["first_size"]
    f = []
    e = []
    for ghost in (None, 0, 1):
        atoms = [
            (("ghost-" if int(i >= n) == ghost else "") + symbol, pos)
            for i, (symbol, pos) in enumerate(zip(case["species"], case["xyz_A"]))
        ]
        mol = gto.M(atom=atoms, basis="cc-pvdz", unit="Angstrom", verbose=0, max_memory=1100)
        mf = scf.RHF(mol)
        mf.conv_tol = 1.0e-11
        mf.kernel()
        if not mf.converged:
            raise ArithmeticError("Unconverged MP2 reference")
        calc = mp.MP2(mf)
        calc.kernel()
        e.append(float(calc.e_tot))
        if energy_only:
            continue
        grad = calc.nuc_grad_method().kernel()
        if (
            not np.isfinite(grad).all()
            or np.linalg.norm(grad.sum(axis=0)) * HARTREE_PER_BOHR > 1e-4
        ):
            raise ArithmeticError("Non-conserving MP2 gradients")
        f.append(-grad * HARTREE_PER_BOHR)
    if energy_only:
        return (e[0] - e[1] - e[2]) * 27.211386245988
    net = f[0] - f[1] - f[2]
    return {
        "interaction_mp2_eV": (e[0] - e[1] - e[2]) * 27.211386245988,
        "gradients_to_force_eV_A": np.array(f).tolist(),
        "mp2_gas_force_eV_A": net[n:].sum(axis=0).tolist(),
    }


def derivatives(source, forces):
    """Numerical differentiation of static energy only. Never feed a perturbed frame to MD."""
    if forces["source_sha256"] != digest(source):
        raise ValueError("Changed reference")
    for r, row in zip(json.loads(source.read_text()), forces["rows"], strict=True):
        if row["id"] != r["id"]:
            raise ValueError("Wrong geometry")
        n = r["first_size"]
        axis = np.array(row["outward_unit_vector"])
        h = 0.0002

        def energy(dx, r=r, n=n, axis=axis):
            x = np.array(r["xyz_A"])
            x[n:] += dx * axis
            return gradients({**r, "xyz_A": x}, energy_only=True)

        left, right = energy(-h), energy(h)
        radial = (left - right) / (2 * h)
        row.update(check_step_A=h, minus_eV=left, plus_eV=right, central_force_eV_A=radial)
        error = abs(row["mp2_radial_eV_A"] - radial)
        print(r["id"], "gradient error", error, flush=True)
        if error > 1.0e-4:
            raise ArithmeticError("Check analytic radial gradient")
    return forces


def audit(weights, source):
    from validate import reference

    evaluate = reference(weights)
    rows = []
    for r in json.loads(source.read_text()):
        n = r["first_size"]
        sp = np.array([HCNO.index(s) for s in r["species"]])
        q = np.array(r["xyz_A"])
        axis = np.average(q[n:], axis=0, weights=MASS[sp[n:]]) - np.average(
            q[:n], axis=0, weights=MASS[sp[:n]]
        )
        axis /= np.linalg.norm(axis)
        _, f = evaluate(sp, q, 36.0)
        gas = f[:, n:].sum(axis=1)
        row = gradients(r)
        numerical = row["interaction_mp2_eV"]
        if abs(numerical - r["smaller_basis"]["mp2_eV"]) > 0.002:
            raise ArithmeticError("Unexpected density-fitting discrepancy")
        mp2 = np.array(row["mp2_gas_force_eV_A"])
        row.update(
            id=r["id"],
            outward_unit_vector=axis.tolist(),
            ani_gas_forces_eV_A=gas.tolist(),
            ani_radial_eV_A=float(gas.mean(axis=0) @ axis),
            mp2_radial_eV_A=float(mp2 @ axis),
            norm_error_eV_A=float(np.linalg.norm(mp2 - gas.mean(axis=0))),
        )
        print(row["id"], row["ani_radial_eV_A"], row["mp2_radial_eV_A"], flush=True)
        rows.append(row)
    return {"source_sha256": digest(source), "basis": "cc-pvdz", "counterpoise": True, "rows": rows}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    write(a.output, derivatives(a.source, audit(a.weights, a.source)))
