"""Counterpoise SC-NEVPT2 with a separate correlation-fitting basis."""

import numpy as np

from flex_electronic import interaction, solve


def blocked_cas(mc, mo, fit):
    """Contract each auxiliary block once. No full (L,p,q) scratch dataset."""
    from types import SimpleNamespace

    from pyscf.ao2mo import _ao2mo

    n = mo.shape[1]
    c, a = mc.ncore, mc.ncas
    active = slice(c, c + a)
    j = np.zeros((n, c))
    k = np.zeros_like(j)
    ppaa = np.zeros((n * n, a * a))
    papa = np.zeros((n * a, n * a))
    for batch in fit.loop(32):
        b = _ao2mo.nr_e2(batch, mo, (0, n, 0, n), aosym="s2")
        block = b.reshape(-1, n, n)
        diag = block.diagonal(axis1=1, axis2=2)
        j += diag.T @ diag[:, :c]
        k += np.einsum("kij,kij->ij", block[:, :, :c], block[:, :, :c])
        pa = block[:, :, active].reshape(-1, n * a)
        papa += pa.T @ pa
        ppaa += b.T @ block[:, active, active].reshape(-1, a * a)
    vj, vk = mc.get_jk(mc.mol, mo[:, :c] @ mo[:, :c].T)
    return SimpleNamespace(
        j_pc=j,
        k_pc=k,
        ppaa=ppaa.reshape(n, n, a, a),
        papa=papa.reshape(n, a, n, a),
        vhf_c=mo.T @ (2 * vj - vk) @ mo,
    )


def fitted_point(job):
    import pyscf
    from pyscf import df, lib, mrpt
    from pyscf.mrpt import dfnevpt2, nevpt2

    # All three calculations have identical ordered atomic orbital functions.
    # Reuse the same three-index RI factors, but recompute one-electron terms.
    cache = []

    def correlation(mc):
        if not cache:
            aux = df.make_auxbasis(mc.mol, mp2fit=True)
            ri = df.DF(mc.mol, auxbasis=aux)
            ri.build()
            if not isinstance(ri._cderi, np.ndarray):
                raise MemoryError("Correlation integrals spilled")
            cache.append(ri)

        def transform(perturbation, mo):
            return dfnevpt2._ERIS(perturbation, mo, cache[0])

        # PySCF 2.15 selects the DF implementation based on process memory
        # reporting. Explicitly supply the implementation in this worker.
        with lib.temporary_env(nevpt2, _ERIS=transform):
            return mrpt.NEVPT(mc, density_fit=False).kernel()

    import gc

    from pyscf.mcscf import df as casdf

    row = {**job, "pyscf": pyscf.__version__, "correlation_fit": "RI", "cas_block": 32}
    buf = None
    gc.collect()
    with lib.temporary_env(casdf, _ERIS=blocked_cas):
        for label in ("pair", "A", "B"):
            row[label], buf = solve(job["xyz_A"], job["basis"], label, buf, correlation=correlation)
            gc.collect()
    row["interaction_eV"] = interaction(row)
    return row


def pairs(role):
    from scipy.spatial.transform import Rotation

    from flex_electronic import TRIPLE, job, reference_cases
    from flex_structure import read, thermal
    from force_quantum import subset

    if role == "reference":
        yield from (p for p in reference_cases() if p["basis"] == TRIPLE)
    elif role == "train":
        for g in subset("train"):
            if g["stratum"] in (1, 2, 3, 4, 5) and (
                g["id"].endswith("-0") or (g["stratum"] in (2, 5) and g["id"].endswith("-1"))
            ):
                yield job(g["id"], role, g["xyz_A"], TRIPLE)
    elif role == "test":
        rng = np.random.default_rng(3847005)
        for T in (298, 714):
            x = thermal(read(), T, 16, rng)[0] @ Rotation.random(16, random_state=rng).as_matrix()
            for j, r in enumerate((3.25, 3.60, 3.9, 4.25, 4.6, 5.25, 6.1, 7.25)):
                y = x[2 * j : 2 * j + 2].copy().reshape(8, 3)
                y[4:, 2] += r
                name = f"orient-{T}-{j}"
                yield job(name, role, y, TRIPLE)
                if j in (1, 4):
                    for sign in (-1, 1):
                        z = y.copy()
                        z[4:, 2] += sign * 0.005
                        yield job(f"{name}-{sign:+d}", role, z, TRIPLE)
    else:
        raise ValueError(role)


def monomers(role):
    from flex_structure import planar, read, thermal

    m = read()
    rng = np.random.default_rng({"train": 869842, "test": 214520}[role])
    n = 48 if role == "train" else 16
    for T in (298, 714, 1100):
        for i, x in enumerate(thermal(m, T, n, rng)[0]):
            yield {"id": f"ch3-{role}-{T}-{i}", "role": role, "T_K": T, "xyz_A": x.tolist()}
    for i in range(n):
        x = planar(m["r0_A"], rng.uniform(0.26, 0.43))
        x[1:] += rng.normal(scale=0.032, size=(3, 3))
        yield {"id": f"ch3-{role}-bend-{i}", "role": role, "T_K": None, "xyz_A": x.tolist()}


def worker(raw, case):
    import json

    from flex_structure import read
    from force_internal import quantum

    dest = raw / (case["id"] + ".json")
    if dest.exists():
        row = read(dest)
        if any(row[k] != v for k, v in case.items()):
            raise ValueError("Stale scratch file")
        return row
    row = (fitted_point if "basis" in case else quantum)(case)
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(row, allow_nan=False))
    tmp.replace(dest)
    return row


if __name__ == "__main__":
    import argparse
    import time
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from pathlib import Path

    from force_samples import write

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("kind", choices=("pairs", "monomers"))
    p.add_argument("roles", nargs="+", choices=("reference", "train", "test"))
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    raw = a.out / "raw"
    raw.mkdir(exist_ok=True, parents=True)
    start = time.perf_counter()
    with ProcessPoolExecutor(a.workers) as pool:
        for role in a.roles:
            data = list((pairs if a.kind == "pairs" else monomers)(role))
            tasks = {pool.submit(worker, raw, x): x["id"] for x in data}
            for i, f in enumerate(as_completed(tasks), 1):
                if f.exception():
                    print("Error", tasks[f], f.exception(), flush=True)
                if a.kind == "pairs" or i % 10 == 0 or i == len(tasks):
                    print(
                        role,
                        i,
                        len(tasks),
                        tasks[f],
                        round(time.perf_counter() - start, 2),
                        flush=True,
                    )
            write([f.result() for f in tasks], a.out / f"{a.kind}_{role}.jsonl")
