"""Reuse AO integral derivatives within one real, small-molecule CASSCF gradient."""

import numpy as np


def reused_gradient(grad, eri):
    mol = grad.mol
    n = mol.nao
    if n > 48 or mol.cart:
        raise ValueError("Derivative cache limited to small spherical bases")
    # (∂i j|kl) has only k/l symmetry. Multiple consumers use the same tensor.
    raw = mol.intor("int2e_ip1", comp=3, aosym="s2kl").reshape(3, n, n, n * (n + 1) // 2)
    idx = np.arange(n)
    hi = np.maximum.outer(idx, idx)
    ind = hi * (hi + 1) // 2 + np.minimum.outer(idx, idx)
    loc = mol.ao_loc_nr()
    original = mol.intor

    def view(name, *args, **kw):
        if name != "int2e_ip1":
            return original(name, *args, **kw)
        if (
            args
            or set(kw) != {"shls_slice", "aosym", "comp"}
            or kw["comp"] != 3
            or kw["aosym"] != "s2kl"
        ):
            raise ValueError("Unexpected derivative request")
        a, b, c, d, e, f, g, h = kw["shls_slice"]
        if (e, f, g, h) != (0, mol.nbas, 0, mol.nbas):
            raise ValueError("Expected all k,l orbitals")
        return raw[:, loc[a] : loc[b], loc[c] : loc[d]]

    def jk(target, dm):
        if target is not mol:
            raise ValueError("Changed geometry")
        # Sum each triangle twice except exactly on the diagonal.
        rho = np.array(dm)
        l, j = np.tril_indices(n)
        packed = rho[:, l, j] + rho[:, j, l] * (l != j)
        coul = -np.einsum("xijt,mt->mxij", raw, packed)
        exch = np.empty_like(coul)
        for i in range(n):
            block = np.take(raw[:, i], ind, axis=-1)
            exch[:, :, i, :] = -np.einsum("xjkl,mjk->mxl", block, rho)
        return coul, exch

    # Private molecule and gradient objects only. PySCF's ordinary formula is unchanged.
    saved1 = mol.__dict__.get("intor")
    saved2 = grad.__dict__.get("get_jk")
    mol.intor = view
    grad.get_jk = jk
    try:
        return grad.kernel(eris=eri)
    finally:
        for obj, key, old in ((mol, "intor", saved1), (grad, "get_jk", saved2)):
            if old is None:
                delattr(obj, key)
            else:
                setattr(obj, key, old)
