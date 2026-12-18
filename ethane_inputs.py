"""Calculate isolated species properties for an unfitted methyl association test.

This module never imports a kinetic mechanism, gas trajectory or experimental rate.
"""

import argparse
import gc
import json
import math
from pathlib import Path

import numpy as np
import pyscf
from pyscf import cc, gto, mp, scf
from scipy.constants import atomic_mass, c, h, physical_constants
from scipy.optimize import minimize

BOHR = physical_constants["Bohr radius"][0]
EH = physical_constants["Hartree energy"][0]
HCM = h * c * 100
MASS = {
    "H": 1.00782503223,
    "C": 12.0,
    "N": 14.00307400443,
    "O": 15.99491461957,
    "He": 4.002602,
    "Ne": 20.1797,
    "Ar": 39.948,
    "Kr": 83.798,
    "Xe": 131.293,
}
PARAMS = {
    "CH3": [1.08],
    "C2H6": [1.53, 1.03, 0.39],
    "He": [],
    "Ar": [],
    "Ne": [],
    "N2": [1.1],
    "H2": [0.74],
    "CO2": [1.16],
    "CH4": [1.09],
}


def geometry(name, p):
    if not len(p):
        return [name], np.zeros((1, 3))
    if name in ("H2", "N2"):
        return [name[0]] * 2, p[0] * np.array([[0.0, 0.0, -0.5], [0.0, 0.0, 0.5]])
    if name == "CO2":
        return list("OCO"), p[0] * np.array([[0.0, 0.0, -1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    if name == "CH4":
        return list("CHHHH"), p[0] / math.sqrt(3) * np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
                [1.0, -1.0, -1.0],
                [-1.0, 1.0, -1.0],
                [-1.0, -1.0, 1.0],
            ]
        )
    angles = np.arange(3) * 2 * np.pi / 3
    disk = np.c_[np.cos(angles), np.sin(angles), np.zeros(3)]
    if name == "CH3":
        return list("CHHH"), np.vstack((np.zeros(3), p[0] * disk))
    if name != "C2H6":
        raise ValueError(name)
    half = np.array([0.0, 0.0, p[0] / 2])
    top = np.vstack((np.zeros(3), p[1] * disk + [0.0, 0.0, p[2]])) + half
    return list("CHHHCHHH"), np.vstack((top, -top))


def reference(symbols, x, basis="cc-pvdz"):
    odd = len(symbols) == 4 and symbols[0] == "C"
    mol = gto.M(
        atom=list(zip(symbols, x)),
        unit="Angstrom",
        basis=basis,
        spin=int(odd),
        verbose=0,
        max_memory=1000,
    )
    mf = scf.UHF(mol) if odd else scf.RHF(mol)
    mf.chkfile = None
    mf.conv_tol = 1.0e-11
    mf.conv_tol_grad = 1.0e-8
    mf.max_cycle = 100
    mf.kernel()
    if not mf.converged:
        raise ArithmeticError("SCF failed")
    if odd and mf.spin_square()[0] > 0.81:
        raise ArithmeticError("Spin contamination")
    return mf


def core(symbols):
    return sum(s in ("C", "N", "O") for s in symbols)


def gradient(symbols, x):
    mf = reference(symbols, x)
    pt = mp.MP2(mf, frozen=core(symbols))
    pt.kernel()
    grad = pt.nuc_grad_method().kernel() * 1.0e-10 / BOHR
    if not np.isfinite(grad).all() or np.max(abs(grad.sum(axis=0))) > 1.0e-5:
        raise ArithmeticError("Gradient failed")
    return float(pt.e_tot), grad


def equilibrium(name):
    p = PARAMS[name]
    if not p:
        return geometry(name, p)
    transform = np.asarray([geometry(name, u)[1] for u in np.eye(len(p))])

    def fun(u):
        e, g = gradient(*geometry(name, u))
        return e, np.einsum("kij,ij->k", transform, g)

    optimum = minimize(fun, p, jac=True, method="BFGS", options={"gtol": 1.0e-6, "maxiter": 50})
    if np.max(abs(optimum.jac)) > 1.0e-5 or min(optimum.x) <= 0:
        raise ArithmeticError(f"Optimization failed: {optimum.message}")
    return geometry(name, optimum.x)


def spectra(symbols, x, masses, dx):
    energy, grad = gradient(symbols, x)
    if np.max(abs(grad)) > 2.0e-5:
        raise ArithmeticError("Nonstationary geometry")
    displacements = (dx * np.eye(x.size)).reshape(-1, *x.shape)
    rows = []
    for d in displacements:
        rows.append(
            ((gradient(symbols, x + d)[1] - gradient(symbols, x - d)[1]) / (2 * dx)).ravel()
        )
        gc.collect()
    raw = np.array(rows)
    weights = np.sqrt(np.repeat(masses, 3))
    force = (raw + raw.T) * 0.5 / np.outer(weights, weights)
    # Project out rigid translation and rotation in mass-weighted coordinates.
    r = x - np.average(x, axis=0, weights=masses)
    ext = [np.tile(a, len(r)) for a in np.eye(3)] + [np.cross(a, r).ravel() for a in np.eye(3)]
    _, s, v = np.linalg.svd(np.array(ext) * weights)
    if s.min() < 1.0e-7:
        raise ArithmeticError("Nonlinear target required")
    eigen = np.linalg.eigvalsh(v[6:] @ force @ v[6:].T)
    if eigen.min() <= 0:
        raise ArithmeticError("Imaginary mode, refusing to compute rates")
    wn = np.sqrt(eigen * EH / (atomic_mass * 1.0e-20)) / (2 * np.pi * c * 100.0)
    inertia = np.eye(3) * np.sum(np.array(masses)[:, None] * r**2) - r.T @ (
        r * np.array(masses)[:, None]
    )
    rot = h / (8 * np.pi**2 * np.linalg.eigvalsh(inertia) * atomic_mass * 1.0e-20 * c * 100.0)
    return {
        "mp2_Eh": energy,
        "gradient_max_Eh_A": float(np.max(abs(grad))),
        "hessian_asymmetry_Eh_A2": float(np.max(abs(raw - raw.T))),
        "hessian_step_A": dx,
        "frequencies_cm": wn.tolist(),
        "rotational_cm": rot.tolist(),
    }


def bound_energy(symbols, x):
    mf = reference(symbols, x)
    solver = cc.CCSD(mf, frozen=core(symbols))
    solver.incore_complete = True
    solver.conv_tol = 1.0e-9
    solver.conv_tol_normt = 1.0e-7
    solver.max_cycle = 100
    eris = solver.ao2mo()
    solver.kernel(eris=eris)
    if not solver.converged:
        raise ArithmeticError("CCSD failed")
    triples = solver.ccsd_t(eris=eris)
    return {
        "hf_Eh": float(mf.e_tot),
        "ccsd_Eh": float(solver.e_tot),
        "triples_Eh": float(triples),
        "ccsd_t_Eh": float(solver.e_tot + triples),
        "hf_S2": float(mf.spin_square()[0]),
    }


def dispersion(symbols, x):
    # Static finite-field response and Koopmans ionization proxy, atomic units.
    mf = reference(symbols, x, "aug-cc-pvdz")
    occ = np.asarray(mf.mo_occ) > 0
    ip = -float(np.max(np.asarray(mf.mo_energy)[occ]))
    f0 = mf.get_hcore()
    mu = mf.mol.intor_symmetric("int1e_r", comp=3)
    dm0 = mf.make_rdm1()

    def response(i, field):
        mf.get_hcore = lambda *args: f0 + field * mu[i]
        mf.kernel(dm0=dm0)
        if not mf.converged:
            raise ArithmeticError("Field SCF failed")
        dm = mf.make_rdm1()
        if np.ndim(dm) == 3:
            dm = np.sum(dm, axis=0)
        return -np.einsum("ij,ji->", dm, mu[i])

    values = []
    for field in [0.0004, 0.0002]:
        values.append(
            np.array([(response(i, field) - response(i, -field)) / (2 * field) for i in range(3)])
        )
    alpha = (4 * values[1] - values[0]) / 3.0
    if min(alpha) <= 0 or ip <= 0 or np.max(abs(values[1] - values[0]) / alpha) > 0.002:
        raise ArithmeticError("Field response unstable")
    return {
        "alpha_a03": float(alpha.mean()),
        "ip_Eh": ip,
        "alpha_components_a03": alpha.tolist(),
        "alpha_raw_a03": np.array(values).tolist(),
    }


def generate(folder, dx, names):
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        dest = folder / (name + ".json")
        if dest.exists():
            raise FileExistsError(dest)
        gc.collect()
        print("Optimizing", name, flush=True)
        symbols, x = equilibrium(name)
        mass = [MASS[s] for s in symbols]
        result = {
            "species": name,
            "symbols": symbols,
            "xyz_A": x.tolist(),
            "mass_u": sum(mass),
            "pyscf": pyscf.__version__,
            "geometry": "MP2/cc-pVDZ frozen core" if len(x) > 1 else "atom",
            "response": "HF/aug-cc-pVDZ",
        }
        if name in ("CH3", "C2H6"):
            print("Energy", name, flush=True)
            result.update(bound_energy(symbols, x))
            gc.collect()
            print("Hessian", name, flush=True)
            result.update(spectra(symbols, x, mass, dx))
            result["energy"] = "CCSD(T)/cc-pVDZ frozen core"
        result.update(dispersion(symbols, x))
        dest.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(name, result["alpha_a03"], result["ip_Eh"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--step", default=0.002, type=float)
    parser.add_argument("--species", choices=list(PARAMS), nargs="+", default=list(PARAMS))
    args = parser.parse_args()
    generate(args.out, args.step, args.species)
