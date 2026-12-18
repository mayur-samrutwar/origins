"""Independent analytic and finite-difference checks of the in-memory derivative path."""

import argparse
import json
import time
from pathlib import Path
import numpy as np
from pyscf import gto
from quantum import solve, EV, param
from scatter import load
from derivatives import reused_gradient


def check(incoming, frame):
    saved = json.loads(frame.read_text())
    cases = []
    for key in ("hydrogen", "methyl"):
        meta, data = load(incoming, key)
        x = np.asarray(saved["x"]) if key == "methyl" else data["x"][17]
        for spin in (0, 2):
            mol = gto.M(atom=list(zip(meta["species"], x)), basis="6-31g*", spin=spin, verbose=0)
            mc, _, _ = solve(mol)
            eri = mc.ao2mo(mc.mo_coeff)
            grad = mc.nuc_grad_method()
            t = time.perf_counter()
            baseline = grad.kernel()
            base_s = time.perf_counter() - t
            t = time.perf_counter()
            before = grad.kernel(eris=eri)
            before_s = time.perf_counter() - t
            t = time.perf_counter()
            fast = reused_gradient(grad, eri)
            after_s = time.perf_counter() - t
            delta = float(np.max(np.abs(fast - baseline))) * EV / param.BOHR
            original = float(np.max(np.abs(before - baseline))) * EV / param.BOHR
            # Independently displace one coordinate in both directions, in angstroms.
            h = 1.0e-4
            e = []
            for sign in (-1, 1):
                q = x.copy()
                q[4, -1] += sign * h
                adj = mol.set_geom_(q, unit="Angstrom", inplace=False)
                e.append(solve(adj, (mol, mc.mo_coeff, mc.ci))[0].e_tot)
            fd = float(abs((e[1] - e[0]) / (2 * h) - fast[4, -1] / param.BOHR)) * EV
            row = dict(
                key=key,
                twice_spin=spin,
                baseline_s=base_s,
                in_core_s=before_s,
                reused_s=after_s,
                max_in_core_delta_eV_A=original,
                max_reused_delta_eV_A=delta,
                finite_difference_eV_A=fd,
            )
            print(row, flush=True)
            if not (fd < 1e-3 and max(delta, original) < 1.0e-8):
                raise ArithmeticError("Gradient agreement failed")
            cases.append(row)
    return dict(
        cases=cases, ratio=sum(r["in_core_s"] for r in cases) / sum(r["reused_s"] for r in cases)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for a in ("incoming", "frame", "out"):
        p.add_argument(a, type=Path)
    a = p.parse_args()
    a.out.write_text(json.dumps(check(a.incoming, a.frame), indent=2, allow_nan=False) + "\n")
