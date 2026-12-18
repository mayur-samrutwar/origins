"""Unrestrained Born-Oppenheimer trajectories for two radical pairs."""

import argparse
import hashlib
import json
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pyscf
from pyscf import fci, gto, mcscf, scf
from pyscf.lib import param
from pyscf.lo.orth import vec_lowdin

from fock import Fock
from metal import MASS, CONV
from scatter import Edges, load

EV = 27.211386245988


def indices(mol, density):
    """Spin-summed Wiberg indices in symmetrically orthogonalized AOs."""
    d = np.asarray(density)
    if d.ndim == 3:
        d = d.sum(axis=0)
    s = mol.intor_symmetric("int1e_ovlp")
    eig, basis = np.linalg.eigh(s)
    if eig.min() <= 1.0e-9 or abs(np.trace(d @ s) - mol.nelectron) > 1.0e-6:
        raise ArithmeticError("Bad overlap or electron count")
    root = (basis * np.sqrt(eig)) @ basis.T
    p = root @ d @ root
    mapping = np.zeros((mol.natm, mol.nao))
    for i, (_, _, a, b) in enumerate(mol.aoslice_by_atom()):
        mapping[i, a:b] = 1.0
    return mapping @ (p * p.T) @ mapping.T


def gradient(mc, backend, reuse=False):
    # PySCF normally regenerates these AO integrals from scratch for a gradient.
    # Reuse the exact in-core integrals at this geometry for the active block.
    eri = mc.ao2mo(mc.mo_coeff)
    mf = mc._scf
    cpu = mf.get_jk
    errors = []
    if backend is not None:
        backend.prepare(mf._eri, mc.mol.nao)

        def checked(mol, dm, *args, **kwargs):
            refj, refk = cpu(mol, dm, *args, **kwargs)
            if np.shape(dm) != (2, mol.nao, mol.nao) or args or kwargs:
                return refj, refk
            j, k = [], []
            for rho in dm:
                v = backend.potential(np.stack([rho, np.zeros_like(rho)]))
                j.append(v[1])
                k.append(v[1] - v[0])
            err = float(max(abs(refj - j).max(), abs(refk - k).max()))
            if err > 2.0e-10:
                raise ArithmeticError("J/K disagreement")
            errors.append(err)
            return np.array(j), np.array(k)

        mf.get_jk = checked
    try:
        grad = mc.nuc_grad_method()
        if reuse:
            from derivatives import reused_gradient

            value = reused_gradient(grad, eri)
        else:
            value = grad.kernel(eris=eri)
        force = -value * EV / param.BOHR
    finally:
        mf.get_jk = cpu
    if backend is not None and not errors:
        raise ArithmeticError("Gradient did not execute the Metal J/K path")
    return force, max(errors, default=0.0)


def solve(mol, prior=None):
    if prior is None:
        triplet = mol.copy()
        triplet.spin = 2
        init = scf.ROHF(triplet)
        init.chkfile = None
        init.kernel()
        if not init.converged:
            raise ArithmeticError("Failed open-shell guess")
        mo, ci = init.mo_coeff, None
    else:
        old, mo, ci = prior
        # The cross-geometry projection is not orthonormal in the new AO metric.
        overlap = mol.intor_symmetric("int1e_ovlp")
        mo = vec_lowdin(scf.addons.project_mo_nr2nr(old, mo, mol), overlap)
        if np.max(abs(mo.T @ overlap @ mo - np.eye(mol.nao))) > 1e-9:
            raise ArithmeticError("Orbital transfer failed")
    mf = scf.RHF(mol)
    mf.chkfile = None
    mf._eri = mol.intor("int2e", aosym="s8")
    nelec = (1, 1) if mol.spin == 0 else (2, 0)
    mc = mcscf.CASSCF(mf, 2, nelec)
    mc.chkfile = None
    if mol.spin == 0:
        mc.fcisolver = fci.direct_spin0.FCI(mol)
    mc.conv_tol = 1e-10
    mc.conv_tol_grad = 2e-6
    mc.max_cycle_macro = 80
    mc.kernel(mo, ci0=ci)
    if not mc.converged:
        raise ArithmeticError("CASSCF did not converge")
    s2 = float(mc.fcisolver.spin_square(mc.ci, 2, nelec)[0])
    if abs(s2 - mol.spin * (mol.spin + 2) / 4) > 1e-6:
        raise ArithmeticError("Changed spin")
    occ = np.linalg.eigvalsh(mc.fcisolver.make_rdm1(mc.ci, 2, nelec))[::-1]
    return mc, s2, occ


def dynamic(
    proposals,
    out,
    trial,
    spin,
    seconds,
    dt,
    basis,
    metal,
    handoff=None,
    reuse=False,
    key="hydrogen",
):
    if handoff is not None:
        key = "methyl"
    if key not in ("hydrogen", "methyl"):
        raise ValueError("Expected a pair of doublet radicals")
    label = "W_CH" if key == "hydrogen" else "W_CC"
    meta, data = load(proposals, key)
    if handoff is not None:
        start_info = json.loads(handoff.read_text())
        trial = start_info["trial"]
    if not (
        0 <= trial < meta["trials"]
        and spin in (0, 2)
        and 0 < dt <= 0.2
        and seconds > 0
        and abs(round(seconds / dt) * dt - seconds) < 1.0e-9
    ):
        raise ValueError("Invalid trial, spin, duration or step")
    x, v = data["x"][trial].copy(), data["v"][trial].copy()
    if handoff is not None:
        x = np.array(start_info.pop("x"))
        v = np.array(start_info.pop("v"))
        if (
            x.shape != v.shape
            or x.shape != (8, 3)
            or not np.isfinite([x, v]).all()
            or np.linalg.norm(x[0] - x[4]) <= start_info["radius_A"]
            or start_info["incoming"] != meta["state_sha256"]
            or hashlib.sha256(np.array([x, v]).tobytes()).hexdigest() != start_info["sha256"]
        ):
            raise ValueError("Inconsistent entrance frame")
    mass = MASS[data["sp"], None]
    step = 0.5 * dt * CONV / mass
    count = round(seconds / dt)
    edges = Edges(1, data["sp"], 4)
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    states = []
    force = None
    prior = None
    with Fock() if metal else nullcontext() as gpu, (out / "steps.jsonl").open("w") as log:
        for k in range(count + 1):
            if k:
                v += step * force
                x += dt * v
            if edges.inspect(x[None], k).any():
                raise ArithmeticError("Outside short-distance guard")
            mol = gto.M(
                atom=list(zip(meta["species"], x)),
                basis=basis,
                spin=spin,
                unit="Angstrom",
                verbose=0,
            )
            mc, s2, occ = solve(mol, prior)
            prior = (mol, mc.mo_coeff, mc.ci)
            force, err = gradient(mc, gpu, reuse)
            if not np.isfinite(force).all():
                raise ArithmeticError("Nonfinite force")
            wbi = indices(mol, mc.make_rdm1())
            if k:
                v += step * force
            total = float(mc.e_tot * EV + np.sum(mass * v * v) / (2 * CONV))
            if not k:
                initial = total
            r = float(np.linalg.norm(x[0] - x[4]))
            row = dict(
                step=k,
                time_fs=k * dt,
                potential_Eh=float(mc.e_tot),
                total_eV=total,
                drift_eV=total - initial,
                r_A=r,
                **{label: float(wbi[0, 4])},
                S2=s2,
                occupations=occ.tolist(),
                max_JK_error_Eh=err,
            )
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            states.append((x.copy(), v.copy(), force.copy(), wbi))
            if k % 50 == 0 or k == count:
                print(
                    trial,
                    spin,
                    k,
                    round(time.perf_counter() - start, 2),
                    r,
                    row[label],
                    row["drift_eV"],
                    flush=True,
                )
        device = gpu.device if gpu else "CPU"
        calls = gpu.calls if gpu else 0
        gpu_s = gpu.seconds if gpu else 0.0
    rows = [json.loads(s) for s in (out / "steps.jsonl").read_text().splitlines()]
    xyz, vel, forces, wbi = map(np.asarray, zip(*states))
    np.savez_compressed(out / "trajectory.npz", x=xyz, v=vel, forces=forces, wbi=wbi)
    result = dict(
        trial=trial,
        source=meta,
        steps=count,
        dt_fs=dt,
        duration_fs=seconds,
        spin=spin,
        initial_impact_A=float(data["impact_A"][trial]),
        initial_energy_eV=float(data["energy_eV"][trial]),
        method="CASSCF(2,2)",
        basis=basis,
        device=device,
        pyscf=pyscf.__version__,
        gpu_builds=calls,
        gpu_s=gpu_s if not metal or 0 < gpu_s <= time.perf_counter() - start else None,
        elapsed_s=time.perf_counter() - start,
        events=edges.report(0, dt, count),
        max_abs_drift_eV=max(abs(r["drift_eV"]) for r in rows),
        closest_A=min(r["r_A"] for r in rows),
        **{"peak_" + label: max(r[label] for r in rows)},
        max_JK_error_Eh=max(r["max_JK_error_Eh"] for r in rows),
    )
    if reuse:
        result["reuse_derivatives"] = True
    if handoff is not None:
        result["handoff"] = start_info
    (out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("incoming", type=Path)
    p.add_argument("out", type=Path)
    how = p.add_mutually_exclusive_group(required=True)
    how.add_argument("--trial", type=int)
    how.add_argument("--handoff", type=Path)
    p.add_argument(
        "--key",
        choices=("hydrogen", "methyl"),
        default="hydrogen",
        help="Direct incoming sample to replay when using --trial",
    )
    p.add_argument("--spin", choices=(0, 2), type=int, required=True, help="Twice spin")
    p.add_argument("--fs", type=float, default=320.0)
    p.add_argument("--dt", type=float, default=0.2)
    p.add_argument("--basis", default="6-31g*")
    p.add_argument("--metal", action="store_true")
    p.add_argument(
        "--reuse",
        action="store_true",
        help="Store derivatives once within each geometry (at most 48 AOs)",
    )
    a = p.parse_args()
    dynamic(
        a.incoming, a.out, a.trial, a.spin, a.fs, a.dt, a.basis, a.metal, a.handoff, a.reuse, a.key
    )
