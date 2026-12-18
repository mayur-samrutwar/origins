"""Metal Coulomb/exchange builds with a mandatory double-precision SCF check."""

import ctypes as ct
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


class Fock:
    def __init__(self):
        lib = self.lib = ct.CDLL(str(HERE.parent / "build/fock.dylib"))
        ptr = ct.c_void_p
        buf = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
        lib.fock_create.argtypes = [ct.c_char_p]
        lib.fock_create.restype = ptr
        lib.fock_eri.argtypes = [ptr, buf, ct.c_size_t, ct.c_uint]
        lib.fock_eri.restype = ct.c_int
        lib.fock_eval.argtypes = [ptr, buf, buf, ct.c_uint]
        lib.fock_eval.restype = ct.c_double
        lib.fock_free.argtypes = [ptr]
        lib.fock_free.restype = None
        lib.fock_device.argtypes = [ptr]
        lib.fock_device.restype = ct.c_char_p
        lib.fock_error.argtypes = []
        lib.fock_error.restype = ct.c_char_p
        self.obj = lib.fock_create((HERE / "fock.metal").read_bytes())
        if not self.obj:
            raise RuntimeError(lib.fock_error().decode())
        self.n = 0
        self.calls = 0
        self.device = lib.fock_device(self.obj).decode()
        self.seconds = 0.0

    def prepare(self, integrals, n):
        data = np.require(integrals, dtype=np.float64, requirements=["C", "A"])
        if not self.obj or not 1 <= n <= 96 or not np.isfinite(data).all():
            raise ValueError("Invalid AO basis, integrals or device")
        if self.lib.fock_eri(self.obj, data, data.size, n):
            raise ValueError(self.lib.fock_error().decode())
        self.n = n

    def potential(self, dm):
        if not self.obj or not self.n or np.iscomplexobj(dm) or np.shape(dm) != (2, self.n, self.n):
            raise ValueError("Expected two real spin densities")
        dm = np.require(dm, dtype=np.float64, requirements=["C", "A"])
        if not np.isfinite(dm).all() or np.max(abs(dm - dm.transpose(0, 2, 1))) > 1e-10:
            raise ValueError("Expected finite symmetric densities")
        out = np.empty_like(dm)
        elapsed = self.lib.fock_eval(self.obj, dm, out, self.n)
        if elapsed < 0:
            raise RuntimeError(self.lib.fock_error().decode())
        if not np.isfinite(out).all():
            raise ArithmeticError("Invalid Fock contribution")
        self.calls += 1
        self.seconds += elapsed
        return out

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.lib.fock_free(self.obj)
        self.obj = None


def uhf(mol, backend, dm=None, tol=1e-10):
    from pyscf import scf

    packed = mol.intor("int2e", aosym="s8")

    def solver():
        mf = scf.UHF(mol)
        mf._eri = packed
        mf.direct_scf = False
        mf.conv_tol = tol
        mf.max_cycle = 80
        mf.chkfile = None
        return mf

    # The GPU builds the two-electron part of the Fock matrices throughout SCF.
    # Force a final independent, ordinary CPU refinement, even if already converged.
    mf = solver()
    if backend is None:
        mf.kernel(dm0=dm)
        if not mf.converged:
            raise ArithmeticError("Reference SCF failed")
        return mf, {}
    backend.prepare(packed, mol.nao)
    before = backend.calls
    fast = solver()

    def potential(mol=None, dm=None, dm_last=None, vhf_last=None, hermi=1):
        return backend.potential(dm)

    fast.get_veff = potential
    fast.kernel(dm0=dm)
    if not fast.converged:
        raise ArithmeticError("GPU SCF failed")
    density = fast.make_rdm1()
    diff = float(np.max(abs(backend.potential(density) - mf.get_veff(dm=density))))
    if diff > 2.0e-10:
        raise ArithmeticError(f"GPU J/K check differs by {diff} Hartree")
    mf.kernel(dm0=density)
    delta = abs(float(mf.e_tot - fast.e_tot))
    if not mf.converged or delta > 5.0e-8:
        raise ArithmeticError("Double precision refinement failed or changed state")
    return mf, dict(builds=backend.calls - before, max_JK_error_Eh=diff, refinement_Eh=delta)
