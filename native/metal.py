"""Python interface to the native Metal potential. Units: angstrom, eV and fs."""

import hashlib
from ctypes import CDLL, c_char_p, c_double, c_int, c_size_t, c_uint, c_void_p
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
HCNO = "HCNO"
CONTACT = np.dtype([("i", "<i4"), ("j", "<i4"), ("r", "<f8")])
MASS = np.array([1.008, 12.011, 14.007, 15.999])
CONV = 0.009648533202185009
KB = 8.617333262145179e-5


def parameters(folder, counts, members):
    parts = []
    for count, element in zip(counts, HCNO):
        if not count:
            continue
        for layer in range(1, 5):
            for tag in ["w", "b"]:
                for k in members:
                    f = folder / f"train{k}/networks/ANN-{element}.nnf-l{layer}.{tag}param"
                    parts.append(np.fromfile(f, dtype="<f4"))
    return np.ascontiguousarray(np.concatenate(parts))


def ptr(a):
    return a.ctypes.data_as(c_void_p)


class Engine:
    def __init__(
        self, folder, species, box, members=tuple(range(8)), compress=True, tile=16384, memo=False
    ):
        if not np.isfinite(box) or box <= 20.4 or box > 1.0e8:
            raise ValueError("Cell side must be finite and longer than 20.4 A")
        self.species = np.asarray(species, dtype=np.int32)
        self.n = len(self.species)
        if (
            self.species.ndim != 1
            or self.n == 0
            or np.any((self.species < 0) | (self.species > 3))
            or np.any(np.diff(self.species) < 0)
        ):
            raise ValueError("Use nonempty HCNO-sorted atomic species codes")
        self.members = tuple(members)
        if (
            not 1 <= len(members) <= 8
            or len(set(members)) != len(members)
            or not set(members) <= set(range(8))
        ):
            raise ValueError("Invalid ensemble")
        self.m = len(members)
        self.box = box
        lib = self.lib = CDLL(str(HERE.parent / "build/lib_origins_metal.dylib"))
        lib.metal_start_v2.argtypes = [
            c_char_p,
            c_void_p,
            c_uint,
            c_void_p,
            c_size_t,
            c_double,
            c_uint,
            c_int,
        ]
        lib.metal_start_v2.restype = c_void_p
        lib.metal_device.argtypes = [c_void_p]
        lib.metal_device.restype = c_char_p
        lib.metal_error.argtypes = []
        lib.metal_error.restype = c_char_p
        lib.metal_evaluate.argtypes = [c_void_p] * 5 + [c_int]
        lib.metal_evaluate.restype = c_int
        lib.metal_contacts.argtypes = [c_void_p, c_void_p]
        lib.metal_contacts.restype = None
        lib.metal_destroy.argtypes = [c_void_p]
        lib.metal_destroy.restype = None
        counts = np.bincount(self.species, minlength=4).astype(np.uint32)
        w = parameters(Path(folder), counts, self.members)
        self.sha = hashlib.sha256(w.tobytes()).hexdigest()
        self.obj = lib.metal_start_v2(
            (HERE / "reactive.metal").read_bytes(),
            ptr(counts),
            self.m,
            ptr(w),
            w.size,
            box,
            tile,
            int(memo),
        )
        if not self.obj:
            raise RuntimeError(lib.metal_error().decode())
        lib.metal_compress.argtypes = [c_void_p, c_int]
        lib.metal_compress.restype = None
        lib.metal_compress(self.obj, compress)
        self.device = lib.metal_device(self.obj).decode()
        self.energies = np.empty(self.m)
        self.forces = np.empty((self.m, self.n, 3))
        self.timing = np.empty(5)
        self.pairs = np.empty(self.n, CONTACT)

        self.trial_energy = None
        self.tagged_energy = None

    def split_trials(self, groups, *, periodic_tags=None, reuse=False):
        """Separate groups. With a tag mask, use a periodic box for each group."""
        ids = np.asarray(groups)
        if (
            not self.obj
            or ids.shape != (self.n,)
            or ids.dtype.kind not in "iu"
            or ids.min() < 0
            or ids.max() >= self.n
        ):
            raise ValueError("Expected an integer trial id per atom")
        count = int(ids.max()) + 1
        ids = np.ascontiguousarray(ids, dtype=np.uint32)
        self.lib.metal_trials.argtypes = [c_void_p, c_void_p, c_uint]
        self.lib.metal_trials.restype = c_int
        self.lib.metal_trial_energy.argtypes = [c_void_p, c_void_p]
        self.lib.metal_trial_energy.restype = None
        if periodic_tags is None:
            if reuse:
                raise ValueError("Reuse requires periodic tags")
            code = self.lib.metal_trials(self.obj, ptr(ids), count)
        else:
            tags = np.asarray(periodic_tags)
            if tags.shape != (self.n,) or not np.isin(tags, [0, 1]).all():
                raise ValueError("Expected a binary tag for each atom")
            tags = np.ascontiguousarray(tags, dtype=np.uint32)
            self.lib.metal_bath.argtypes = [c_void_p, c_void_p, c_uint, c_void_p]
            self.lib.metal_bath.restype = c_int
            self.lib.metal_bath_output.argtypes = [c_void_p] * 3
            self.lib.metal_bath_output.restype = None
            code = self.lib.metal_bath(self.obj, ptr(ids), count, ptr(tags))
            if not code:
                if reuse:
                    self.lib.metal_bath_reuse.argtypes = [c_void_p]
                    self.lib.metal_bath_reuse.restype = None
                    self.lib.metal_bath_reuse(self.obj)
                self.tagged_energy = np.empty((self.m, count))
                self.nearest = np.empty(count, CONTACT)
        if code:
            raise ValueError(self.lib.metal_error().decode())
        self.trial_energy = np.empty((self.m, count))

    def evaluate(self, x, always=False):
        """Results are views reused at the next call. Atomic self energies cancel at fixed composition."""
        x = np.ascontiguousarray(x, dtype=np.float64)
        if x.shape != (self.n, 3) or not self.obj:
            raise ValueError("Invalid positions or closed solver")
        n = self.lib.metal_evaluate(
            self.obj, ptr(x), ptr(self.energies), ptr(self.forces), ptr(self.timing), always
        )
        if n < 0:
            raise RuntimeError(self.lib.metal_error().decode())
        if not np.isfinite(self.energies).all() or not np.isfinite(self.forces).all():
            raise ArithmeticError("Non-finite energies or forces")
        if self.trial_energy is not None:
            self.lib.metal_trial_energy(self.obj, ptr(self.trial_energy))
            if self.tagged_energy is not None:
                self.lib.metal_bath_output(self.obj, ptr(self.tagged_energy), ptr(self.nearest))
                if (
                    not np.isfinite(self.tagged_energy).all()
                    or not np.isfinite(self.nearest["r"]).all()
                ):
                    raise ArithmeticError("Non-finite periodic result")
            if not np.isfinite(self.trial_energy).all():
                raise ArithmeticError("Non-finite trial energy")
        if n > len(self.pairs):
            self.pairs = np.empty(n * 2, CONTACT)
        self.lib.metal_contacts(self.obj, ptr(self.pairs))
        return self.energies, self.forces, self.pairs[:n]

    def close(self):
        if self.obj:
            self.lib.metal_destroy(self.obj)
            self.obj = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
