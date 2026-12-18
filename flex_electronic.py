"""Counterpoise-corrected SC-NEVPT2 on methyl entrance structures."""

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

from capture_surface import CONTROLS, MONOMER, geometry
from flex_structure import BASIS, HARTREE, read, thermal

TRIPLE = "aug-cc-pvtz"
CUTS = (2.55, 2.85, 3.1, 3.35, 3.6, 3.85, 4.1, 4.5, 5.2, 6.2)
STEP = 0.004


def fast_eri(df):
    """Transform just the needed orbital pairs from the real DF factors."""
    from pyscf import lib

    original = df.ao2mo

    def ao2mo(coeff, compact=True):
        if compact or not isinstance(coeff, (list, tuple)) or len(coeff) != 4:
            return original(coeff, compact=compact)
        a, b, c, d = coeff
        # L[P,mu,nu] symmetric. Avoid forming every virtual-virtual pair
        # when the other side is an active pair.
        buf = df._cderi
        if not isinstance(buf, np.ndarray):
            return original(coeff, compact=compact)
        if min(a.shape[1], b.shape[1]) > 8 and max(c.shape[1], d.shape[1]) <= 2:
            x = np.empty((len(buf), c.shape[1] * d.shape[1]))
            for i in range(0, len(buf), 64):
                end = min(i + 64, len(buf))
                x[i:end] = (c.T @ lib.unpack_tril(buf[i:end]) @ d).reshape(end - i, -1)
            return (
                (a.T @ lib.unpack_tril(np.ascontiguousarray(x.T @ buf)) @ b)
                .reshape(x.shape[1], -1)
                .T.copy()
            )
        out = np.zeros((a.shape[1] * b.shape[1], c.shape[1] * d.shape[1]))

        def part(x, y, L):
            return ((x.T @ L) @ y if x.shape[1] < y.shape[1] else x.T @ (L @ y)).reshape(len(L), -1)

        for i in range(0, len(buf), 96):
            L = lib.unpack_tril(buf[i : i + 96])
            x = part(a, b, L)
            out += x.T @ (x if a is c and b is d else part(c, d, L))
        return out

    df.ao2mo = ao2mo
    return original


def solve(x, basis, mode, buf, fast):
    from pyscf import df, fci, gto, mcscf, mrpt, scf

    labels = [
        ("ghost-" if (mode == "A" and i >= 4) or (mode == "B" and i < 4) else "") + s
        for i, s in enumerate("CHHHCHHH")
    ]
    pair = mode == "pair"
    m = gto.M(
        atom=list(zip(labels, x, strict=True)),
        unit="Angstrom",
        basis=basis,
        spin=2 if pair else 1,
        verbose=0,
        max_memory=1050,
    )
    aux = df.make_auxbasis(m)
    hf = scf.ROHF(m).density_fit(auxbasis=aux)
    if buf is not None:
        hf.with_df._cderi = buf
    hf.chkfile = None
    hf.conv_tol = 2.0e-10
    hf.max_cycle = 100
    hf.kernel()
    if not hf.converged:
        raise ArithmeticError("ROHF failed")
    if pair:
        sing = m.copy()
        sing.spin = 0
        ref = scf.RHF(sing).density_fit(auxbasis=aux)
        ref.with_df._cderi = hf.with_df._cderi
        ref.chkfile = None
        mc = mcscf.DFCASSCF(ref, 2, 2, auxbasis=aux)
        mc.fcisolver = fci.direct_spin0.FCI(sing)
    else:
        mc = mcscf.DFCASSCF(hf, 1, (1, 0), auxbasis=aux)
    mc.with_df._cderi = hf.with_df._cderi
    mc.chkfile = None
    mc.conv_tol = 1.0e-9
    mc.conv_tol_grad = 1.0e-5
    mc.max_cycle_macro = 90
    mc.kernel(hf.mo_coeff)
    if not mc.converged:
        raise ArithmeticError("CASSCF failed")
    ss = float(fci.spin_op.spin_square0(mc.ci, mc.ncas, mc.nelecas)[0])
    if abs(ss - (0.0 if pair else 0.75)) > 1.0e-6:
        raise ArithmeticError("Spin error")
    occ = np.linalg.eigvalsh(mc.fcisolver.make_rdm1(mc.ci, mc.ncas, mc.nelecas))
    fit = mc._scf.with_df
    if fast:
        save = fast_eri(fit)
    try:
        correction = float(mrpt.NEVPT(mc).kernel())
    finally:
        if fast:
            fit.ao2mo = save
    if not (math.isfinite(mc.e_tot + correction) and correction < 0):
        raise ArithmeticError("Invalid electronic energy")
    return {
        "cas_Eh": float(mc.e_tot),
        "correlation_Eh": correction,
        "occupations": occ.tolist(),
        "spin2": ss,
    }, hf.with_df._cderi


def total(d):
    return d["cas_Eh"] + d["correlation_Eh"]


def interaction(row):
    return (total(row["pair"]) - total(row["A"]) - total(row["B"])) * HARTREE


def point(job, fast=True):
    import pyscf

    result = {**job, "pyscf": pyscf.__version__, "optimized_transform": fast}
    buf = None
    for name in ("pair", "A", "B"):
        result[name], buf = solve(job["xyz_A"], job["basis"], name, buf, fast)
    result["interaction_eV"] = interaction(result)
    return result


def job(name, role, x, basis=BASIS):
    return {"id": name, "role": role, "basis": basis, "xyz_A": np.asarray(x).tolist()}


def reference_cases():
    x = np.asarray(json.loads(MONOMER.read_text())["xyz_A"])
    for b in (BASIS, TRIPLE):
        tag = "dz" if b == BASIS else "tz"
        yield job(tag + "-far", "reference", geometry(x, CONTROLS["face"], 20.0), b)
        for r in (3.10, 3.60):
            for k in ("face", "edge", "cross"):
                yield job(f"{tag}-{k}-{r:.2f}", "reference", geometry(x, CONTROLS[k], r), b)


def cases(n, seed, role):
    """Radial stratification for electronic quadrature only, no trajectory selection."""
    rng = np.random.default_rng(seed)
    samples = qmc.Sobol(6, scramble=True, seed=seed).random_base2(int(math.log2(n)))
    mol = read()
    distorted, _ = thermal(mol, 620, 2 * n, rng)
    eq = np.array(json.loads(MONOMER.read_text())["xyz_A"])
    for i, s in enumerate(samples):
        r = float(np.interp(s[0], [0.0, 0.15, 0.8, 1.0], [2.50, 2.85, 3.95, 5.5]))
        if role == "rigid":
            x = geometry(eq, s[1:], r)
        else:
            x = distorted[2 * i : 2 * i + 2] @ Rotation.random(2, random_state=rng).as_matrix()
            x = x.reshape(8, 3)
            x[4:, 2] += r
        yield job(f"{role}-{i:03d}", role, x)


def jobs(kind):
    if kind == "reference":
        yield from reference_cases()
    elif kind == "test":
        for i, p in enumerate(cases(64, 93749, "test")):
            yield p
            if i < 10:
                for sign in (-1, 1):
                    x = np.asarray(p["xyz_A"])
                    x[4:, 2] += sign * STEP
                    yield job(f"force-{i:03d}-{sign:+d}", "force", x)
    elif kind == "train":
        yield from cases(128, 23557, "rigid")
        yield from cases(256, 58153, "flex")
    else:
        raise ValueError(kind)


def calculate(path, case):
    dest = path / (case["id"] + ".json")
    if dest.exists():
        old = json.loads(dest.read_text())
        if any(old[k] != v for k, v in case.items()):
            raise ValueError("Stale input")
        return
    row = point(case)
    tmp = dest.with_suffix(".partial")
    tmp.write_text(json.dumps(row, allow_nan=False) + "\n")
    tmp.replace(dest)


def run(path, kind, workers):
    path.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    failures = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        queue = {pool.submit(calculate, path, c): c["id"] for c in jobs(kind)}
        for i, f in enumerate(as_completed(queue), 1):
            if f.exception():
                failures.append(queue[f])
                print("Failed", queue[f], f.exception(), flush=True)
            if i % 8 == 0 or i == len(queue):
                print(i, len(queue), round(time.perf_counter() - start, 1), flush=True)
    if failures:
        raise ArithmeticError(failures)


def pack(path, out, kind):
    rows = []
    for c in jobs(kind):
        row = json.loads((path / (c["id"] + ".json")).read_text())
        if any(row[k] != v for k, v in c.items()):
            raise ValueError("Stale calculation")
        rows.append(row)
    with out.open("x") as f:
        for row in rows:
            f.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("kind", choices=["reference", "train", "test"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--pack", type=Path)
    args = parser.parse_args()
    if args.pack:
        pack(args.raw, args.pack, args.kind)
    else:
        run(args.raw, args.kind, args.workers)
