"""An unfitted, energy-resolved model for CH3 + CH3 (+ bath).

This file reads only molecular structure calculations. No fitted association
rates, stabilization probabilities, mechanism or laboratory targets. See ETHANE.md.
"""

import json
import math
from pathlib import Path

import numpy as np
from scipy import fft, linalg, special
from scipy.constants import Boltzmann as KB
from scipy.constants import atomic_mass, c, h, physical_constants

ROOT = Path("evidence/ethane")
HCM = h * c * 100.0
BOHR = physical_constants["Bohr radius"][0]
EH = physical_constants["Hartree energy"][0]
B = 5.0 / 3.0  # relative translational energy distribution of dispersion encounters
ENTRANCE = B + 3.0  # plus three rotational quadratic pairs, two nonlinear rotors
SINGLET = 0.25
UNORDERED = 0.5
BATHS = ("He", "Ne", "Ar", "N2", "H2", "CO2", "CH4")


def molecules(root=ROOT):
    return {
        name: json.loads((root / "molecules" / (name + ".json")).read_text())
        for name in ("CH3", "C2H6", *BATHS)
    }


def depth_cm(m, energy="ccsd_t_Eh"):
    a, p = m["CH3"], m["C2H6"]
    return (
        (2 * a[energy] - p[energy]) * EH / HCM
        + sum(a["frequencies_cm"])
        - 0.5 * sum(p["frequencies_cm"])
    )


def london(x, y):
    """Single oscillator London C6, atomic units."""
    i, j = x["ip_Eh"], y["ip_Eh"]
    return 1.5 * x["alpha_a03"] * y["alpha_a03"] * i * j / (i + j)


def mass(x, y):
    return atomic_mass / (1.0 / x["mass_u"] + 1.0 / y["mass_u"])


def capture(x, y, T):
    """Thermal mean of relative speed times 3 pi [C6/(4 E)]^(1/3), m3/s."""
    c6 = london(x, y) * EH * BOHR**6
    return (
        3
        * math.pi
        * (c6 / (4 * KB * T)) ** (1 / 3)
        * math.sqrt(8 * KB * T / (math.pi * mass(x, y)))
        * math.gamma(B)
    )


def rotor(mol):
    # Proper rotational symmetry numbers of planar CH3 and staggered C2H6.
    if mol["species"] not in ("CH3", "C2H6"):
        raise ValueError("Unexpected rotor")
    return math.sqrt(math.pi / math.prod(mol["rotational_cm"])) / 6.0


def oscillator_counts(freq, step, n):
    """Beyer-Swinehart counts, with the vibrational ground level at zero."""
    states = np.zeros(n)
    states[0] = 1.0
    for f in freq:
        k = round(f / step)
        if k < 1:
            raise ValueError("Vibrational grain too large")
        if k < n:
            size = (n // k) * k
            block = states[:size].reshape(-1, k)
            np.cumsum(block, axis=0, out=block)
            if size < n:
                states[size:] += states[size - k : n - k]
    return states


def weights(power, n):
    """Coefficients of (1-z)^(-power). Their convolution adds powers."""
    w = np.ones(n)
    w[1:] = np.cumprod(1 + (power - 1.0) / np.arange(1, n))
    return w


def phase_space(m, T, step, n, method):
    a, p = m["CH3"], m["C2H6"]
    theta = KB * T / HCM
    # Midpoint excess E_j=(j+1/2) step. The classical rotor weights center
    # the product grains at (i+3/4) step; the offset aligns the two grids.
    threshold = round(depth_cm(m, method) / step - 0.25)
    if threshold <= 0:
        raise ArithmeticError("No bound well in the supplied energies")
    size = threshold + n
    vib = oscillator_counts(p["frequencies_cm"], step, size)
    # Split off two quadratic momenta. Their density on the grid is constant.
    rest = np.convolve(vib, weights(0.5, size))[:size]
    density = np.cumsum(rest)
    react = oscillator_counts(a["frequencies_cm"] * 2, step, n)
    j = np.arange(n) + 0.5
    flux = np.convolve(react, j ** (ENTRANCE - 1.0) / math.gamma(ENTRANCE))[:n]
    incoming = flux * np.exp(-j * step / theta)
    incoming /= incoming.sum()
    high = UNORDERED * SINGLET * capture(a, a, T)
    lam3 = (h / math.sqrt(2 * math.pi * mass(a, a) * KB * T)) ** 3
    # Microcanonical detailed balance. The two doublet degeneracies cancel
    # the spin weight of capture. All Boltzmann factors cancel analytically.
    kd = (
        high
        * (2 * rotor(a) * theta**1.5) ** 2
        * (step / theta) ** ENTRANCE
        * flux
        / (lam3 * rotor(p) * step**1.5 * density[threshold:])
    )
    return rest, density, threshold, incoming, kd, high


def collision(rest, density, start, n, tau, order=None):
    """Average a reversible energy exchange over thermal bath encounters.

    S quanta shared between one pair of internal momenta and the gas are
    repartitioned with weights 1 and w_B. w_(1+B)(S)^(-1) has an exact beta
    integral. Gauss-Jacobi quadrature separates this sum into two factors.
    Returns transitions among live grains, first crossings below the threshold,
    and high-energy overflow. No boundary mass is credited to stabilization.
    """
    size = start + n
    y_max = math.ceil(48 * tau) + 4
    if order is None:
        order = max(96, math.ceil(3.2 * math.sqrt(size + y_max)))
    nodes, quad = special.roots_jacobi(order, B - 1, 0.0)
    t = (nodes + 1) * 0.5
    quad *= B / (2**B)
    z = np.exp(-np.arange(y_max + 1) / tau)
    wb = weights(B, y_max + size)
    thermal = wb[: y_max + 1] * z * (-math.expm1(-1.0 / tau)) ** B
    # Quadrature accuracy for the full range of accessible total energies.
    powers = np.unique(np.r_[0, 1, 2, np.geomspace(3, size + y_max, 40).astype(int)])
    moment = (t[None, :] ** powers[:, None]) @ quad
    qerr = float(np.max(abs(moment * weights(B + 1, size + y_max + 1)[powers] - 1)))
    if qerr > 2.0e-8 or abs(thermal.sum() - 1.0) > 1.0e-11:
        raise ArithmeticError("Collision quadrature not converged")
    # U[j,t]=sum_{r<=j} rest[r] t^(j-r). r is the spectator energy.
    u = np.empty((size, order))
    u[0] = rest[0]
    for i in range(1, size):
        u[i] = t * u[i - 1] + rest[i]
    # V[d,t]=t^d sum_y p_T(y) w_B(y+d) t^y. Evaluate correlations by FFT.
    # Below-threshold transitions are calculated explicitly by convolution.
    m = fft.next_fast_len(2 * size + y_max + 1)
    base = fft.rfft(wb, n=m)
    v = np.empty_like(u)
    cooling = np.zeros(n)
    for k in range(0, order, 24):
        sl = slice(k, k + 24)
        po = t[sl, None] ** np.arange(max(size, y_max + 1))
        y = thermal * po[:, : y_max + 1]
        x = fft.irfft(fft.rfft(y[:, ::-1], n=m) * base, n=m)[:, y_max : y_max + size]
        x = x * po[:, :size] * quad[sl, None]
        v[:, sl] = x.T
        # j < start, d >= 1, i=j+d.
        conv = fft.rfft(u[:start, sl].T, n=m) * fft.rfft(x, n=m)
        cooling += fft.irfft(conv.sum(axis=0), n=m)[start:size]
    live = density[start:]
    cooling /= live
    # A[j,d] is the unnormalized downward flux from j+d to j.
    a = u[start:] @ v[:n].T
    P = np.empty((n, n))
    decay = np.exp(-np.arange(size) / tau)
    for i in range(n):
        P[i, i:] = a[i, : n - i] * decay[: n - i] / live[i]
        P[i + 1 :, i] = a[i, 1 : n - i] / live[i + 1 :]
    # Explicit tail for large upward jumps, checked independently of cooling.
    up = u[start:] @ (v[1:].T @ decay[1:]) / live
    overflow = up - np.triu(P, 1).sum(axis=1)
    row_error = float(abs(P.sum(axis=1) + cooling + overflow - 1).max())
    if min(P.min(), cooling.min(), overflow.min()) < -2.0e-9 or row_error > 2.0e-8:
        raise ArithmeticError(f"Kernel failed probability conservation: {row_error}")
    # Only clear negative FFT/cancellation roundoff after checking it.
    return P, np.maximum(cooling, 0.0), np.maximum(overflow, 0.0), row_error, qerr


class Model:
    """One temperature, any number of bath pressures. Rates use cm³/molecule/s."""

    def __init__(self, m, T, step=10.0, cut=40.0, method="ccsd_t_Eh"):
        if not (math.isfinite(T) and 100 <= T <= 1000 and step > 0 and cut >= 20):
            raise ValueError("Expected 100–1000 K, positive grain and at least 20 thermal units")
        tau = KB * T / HCM / step
        n = math.ceil(cut * tau) + 1
        if n > 5000 or step < 3.0:
            raise ValueError("Grid too large")
        self.temperature = T
        self.m = m
        self.step = step
        rest, g, start, self.flux, self.diss, self.high = phase_space(m, T, step, n, method)
        self.P, self.down, self.overflow, rowerr, qerr = collision(rest, g, start, n, tau)
        self.eq = g[start:] * np.exp(-np.arange(n) / tau)
        self.diagnostics = {
            "step_cm": step,
            "cut_kT": cut,
            "energy": method,
            "levels": n,
            "threshold_bin": start,
            "row_error": rowerr,
            "quadrature_relative_error": qerr,
            "high_cm3_s": self.high * 1e6,
            "well_cm": depth_cm(m, method),
        }
        self._spectrum = None

    def spectrum(self):
        """Diagonalize once per temperature. Pressure only changes the clock Z."""
        if self._spectrum is None:
            w = np.sqrt(self.eq / self.eq[0])
            A = np.eye(len(w)) - self.P * w[:, None] / w[None, :]
            if np.max(np.abs(A - A.T)) > 2.0e-10:
                raise ArithmeticError("Detailed balance failed")
            val, U = linalg.eigh(
                np.diag(self.diss), A, driver="gvd", overwrite_a=True, overwrite_b=True
            )
            if np.min(val) <= 0:
                raise ArithmeticError("Nonpositive decay mode")
            left = (self.flux / w) @ U
            right = U.T @ (w[:, None] * np.column_stack((self.down, self.overflow)))
            self._spectrum = (val, left[:, None] * right)
        return self._spectrum

    def rate(self, pressure_Pa, gas, fast=False):
        if not (0 <= pressure_Pa <= 1.0e9) or gas not in BATHS:
            raise ValueError("Unknown bath or invalid pressure")
        if pressure_Pa == 0:
            return {"rate": 0.0, "conditional": 0.0, "tail_bound": 0.0, "frequency": 0.0}
        T = self.temperature
        Z = pressure_Pa / (KB * T) * capture(self.m["C2H6"], self.m[gas], T)
        if fast:
            val, weights = self.spectrum()
            stable, tail = (Z / (val + Z)) @ weights
            if not (0 <= stable <= 1 + 2.0e-8 and -1.0e-9 <= tail <= 1 + 2.0e-8):
                raise ArithmeticError("Invalid accelerated probability")
            return {
                "rate": float(stable * self.high * 1.0e6),
                "conditional": float(stable),
                "tail_bound": float(tail),
                "frequency": float(Z),
            }
        # The competing exponential clocks are encounter (Z) and breakup (kd).
        q = Z / (Z + self.diss)
        matrix = np.eye(len(q)) - q[:, None] * self.P
        rhs = q[:, None] * np.column_stack((self.down, self.overflow))
        prob = linalg.solve(matrix, rhs, check_finite=False)
        if (
            prob.min() < -2.0e-9
            or prob.sum(axis=1).max() > 1.0 + 2.0e-8
            or not np.isfinite(prob).all()
        ):
            raise ArithmeticError("Invalid first-passage probabilities")
        stable, tail = self.flux @ prob
        return {
            "rate": float(stable * self.high * 1.0e6),
            "conditional": float(stable),
            "tail_bound": float(tail),
            "frequency": float(Z),
        }
