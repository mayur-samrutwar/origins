"""Quadrupole and imaginary-frequency UHF response of the isolated planar methyl."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

from ethane_model import BOHR
from flex_structure import HARTREE, planar, read


def assemble(tensors):
    aa, ab, bb = (q.reshape(q.shape[0] * q.shape[1], -1) for q in tensors)
    return np.block([[aa, ab], [ab.T, bb]])


def integrate(alpha, n):
    # C6 = integral Tr[alpha_A T alpha_B T] dw/(2 pi), T = I - 3 rr^T.
    x, w = np.polynomial.legendre.leggauss(n)
    u = (1 + x) / (1 - x)
    weight = w / (np.pi * (1 - x) ** 2)
    a = alpha(u)
    parallel = a[:, :2].mean(axis=1)
    diff = a[:, 2] - parallel
    aa = weight @ (parallel**2)
    ad = weight @ (parallel * diff)
    dd = weight @ (diff**2)
    co = np.array([6 * aa + 2 * ad, 3 * ad, 9 * dd, dd, -6 * dd])
    return co, float(6 * weight @ (a.mean(axis=1) ** 2))


def response(basis):
    import pyscf
    from pyscf.tdscf.uhf import get_ab

    from ethane_inputs import reference

    x = planar(read()["r0_A"])
    mf = reference(list("CHHH"), x, basis)
    mol = mf.mol
    r = mol.atom_coords()
    dm0 = mf.make_rdm1()
    rr = mol.intor("int1e_rr", comp=9).reshape(3, 3, mol.nao, mol.nao)
    second = np.einsum("i,ij,ik->jk", mol.atom_charges(), r, r) - np.einsum(
        "ij,abji->ab", dm0.sum(axis=0), rr
    )
    Q = (3 * second - np.eye(3) * np.trace(second)) * 0.5
    mu = mol.intor_symmetric("int1e_r", comp=3)
    D = np.vstack(
        [
            np.einsum("ia,xij,jb->abx", c[:, o > 0], mu, c[:, o == 0], optimize=True).reshape(-1, 3)
            for c, o in zip(mf.mo_coeff, mf.mo_occ, strict=True)
        ]
    )
    A, B = map(assemble, get_ab(mf))
    # Solve the full real spin-conserving linear-response system in the
    # (X+Y, X-Y) coordinates. No truncated sum of low excited states.
    L = np.linalg.cholesky(A - B)
    omega2, U = eigh(L.T @ (A + B) @ L)
    if omega2.min() <= 0:
        raise ArithmeticError("Unstable reference")
    strengths = 2 * (U.T @ L.T @ D) ** 2

    def alpha(u):
        return (1 / (omega2[None, :] + u[:, None] ** 2)) @ strengths

    co, iso = integrate(alpha, 64)
    coarse, iso32 = integrate(alpha, 32)
    static = alpha(np.zeros(1))[0]
    f0 = mf.get_hcore()

    def dipole(i, z):
        mf.get_hcore = lambda *args: f0 + z * mu[i]
        mf.kernel(dm0=dm0)
        if not mf.converged:
            raise ArithmeticError("Finite-field SCF failed")
        return -np.einsum("ij,ji->", mf.make_rdm1().sum(axis=0), mu[i])

    step = 0.0002
    finite = np.array([(dipole(i, step) - dipole(i, -step)) / (2 * step) for i in range(3)])
    if (
        np.max(abs(finite / static - 1)) > 5e-4
        or abs(static[0] - static[1]) > 1e-5
        or np.max(abs(coarse - co)) > 1e-5
        or np.max(abs(Q - np.diag([-0.5, -0.5, 1]) * Q[2, 2])) > 1e-5
    ):
        raise ArithmeticError("Response check failed")
    # Q = integral rho(r) (3z^2-r^2)/2 dr. The two identical molecules
    # have the same axis convention and zero equilibrium dipole.
    qq = 0.75 * Q[2, 2] ** 2 * np.array([1, -5, 35, 2, -20])
    return {
        "pyscf": pyscf.__version__,
        "basis": basis,
        "method": "UHF + TDHF",
        "transitions": len(D),
        "static_a03": static.tolist(),
        "finite_a03": finite.tolist(),
        "step_au": step,
        "oscillator_sum": strengths.sum(axis=0).tolist(),
        "quadrupole_au": Q.tolist(),
        "c6_iso_au": iso,
        "c6_iso_32_au": iso32,
        "c6_au": co.tolist(),
        "repulsion_eV_A5": (qq * HARTREE * (BOHR * 1e10) ** 5).tolist(),
        "dispersion_eV_A6": (co * HARTREE * (BOHR * 1e10) ** 6).tolist(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    data = {}
    for key in ("aug-cc-pvdz", "aug-cc-pvtz"):
        data[key] = response(key)
        print(key, data[key]["static_a03"], data[key]["c6_iso_au"], flush=True)
    with a.out.open("x") as fp:
        json.dump(data, fp, allow_nan=False, indent=2)
        fp.write("\n")
