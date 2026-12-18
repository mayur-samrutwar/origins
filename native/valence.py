"""Full-valence CASSCF checks on unmodified CH3 + H trajectory frames."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyscf
from pyscf import fci, gto, mcscf, scf
from pyscf.mcscf import avas

from quantum import indices


def valence(x):
    mol = gto.M(atom=list(zip("CHHHH", x)), spin=0, basis="cc-pvdz", verbose=0)
    init = mol.copy()
    init.spin = 2
    mf = scf.ROHF(init)
    mf.chkfile = None
    mf.kernel()
    if not mf.converged:
        raise ArithmeticError("ROHF guess failed")
    ncas, e, mo = avas.kernel(mf, ["C 2s", "C 2p", "H 1s"], threshold=0.2, verbose=0)
    if e != 8 or not 8 <= ncas <= 10:
        raise ArithmeticError(f"AVAS selected {ncas} orbitals and {e} electrons")
    base = scf.RHF(mol)
    base.chkfile = None
    base._eri = mol.intor("int2e", aosym="s8")
    mc = mcscf.CASSCF(base, ncas, 8)
    mc.chkfile = None
    mc.fcisolver = fci.direct_spin0.FCI(mol)
    mc.conv_tol = 1e-9
    mc.conv_tol_grad = 1.0e-5
    mc.max_cycle_macro = 80
    mc.kernel(mo)
    if not mc.converged:
        raise ArithmeticError("CASSCF did not converge")
    s2 = float(mc.fcisolver.spin_square(mc.ci, ncas, mc.nelecas)[0])
    dm = mc.fcisolver.make_rdm1(mc.ci, ncas, mc.nelecas)
    occ = np.linalg.eigvalsh(dm)[::-1]
    return dict(
        active_orbitals=int(ncas),
        energy_Eh=float(mc.e_tot),
        S2=s2,
        occupations=occ.tolist(),
        W_CH=float(indices(mol, mc.make_rdm1())[0, 4]),
    )


def check(folder, out):
    data = json.loads((folder / "summary.json").read_text())
    if data["source"]["key"] != "hydrogen" or data["spin"] != 0:
        raise ValueError("Require the hydrogen singlet")
    with np.load(folder / "trajectory.npz") as saved:
        x, w = saved["x"], saved["wbi"][:, 0, 4]
    r = np.linalg.norm(x[:, 0] - x[:, 4], axis=1)
    starts = np.where(r <= 1.2 * (0.76 + 0.31))[0]
    times = {0, len(x) - 1, int(w.argmax())}
    if len(starts):
        times.add(int(starts[0]))
    result = dict(
        trial=data["trial"],
        pyscf=pyscf.__version__,
        method="CASSCF, 8 electrons, AVAS threshold 0.2",
        basis="cc-pVDZ",
        frames=[],
    )
    for i in sorted(times):
        item = dict(step=i, time_fs=data["dt_fs"] * i, r_A=float(r[i]), original_W_CH=float(w[i]))
        try:
            item.update(valence(x[i]))
        except ArithmeticError as e:
            item["failure"] = str(e)
        print(i, item, flush=True)
        result["frames"].append(item)
        out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    check(a.folder, a.out)
