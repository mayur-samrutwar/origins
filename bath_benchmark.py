"""Compare the unchanged long-time kinetic model with laboratory data."""

from math import pi, sqrt

from scipy.constants import Boltzmann, atomic_mass, torr

from origins.kinetics import arr, thermal


def methyl_rate(T, pressure_Pa=None):
    """Return the implemented rate or its explicit high-pressure limit."""
    high = pressure_Pa is None
    if high:
        pressure_Pa = 1.0e5  # Only used to identify the source row.
    n = pressure_Pa / (Boltzmann * T) * 1.0e-6
    ((k, row),) = [
        (k, row) for a, b, k, _, _, row in thermal(T, n) if a == ("CH3", "CH3") and b == ("C2H6",)
    ]
    return arr(row["high-P-rate-constant"], T) if high else k


def benchmark():
    # Cody et al., J. Phys. Chem. A 106, 6060–6067 (2002), He bath.
    # Central values in the authors' summary and NIST data records.
    data = [
        (298, 0.6, 2.15),
        (298, 1.0, 2.44),
        (202, 0.6, 5.04),
        (202, 1.0, 5.25),
        (202, 2.0, 6.52),
    ]
    rows = []
    for temp, pressure, obs in data:
        observed = obs * 1.0e-11
        model = methyl_rate(temp, torr * pressure)
        rows.append(
            {
                "T_K": temp,
                "torr": pressure,
                "measured": observed,
                "model": model,
                "ratio": model / observed,
            }
        )
    # Sangwan et al. (2015), measured over 1–100 bar He. Compare their
    # high-pressure fit with the same limit of the mechanism, not a 1 bar rate.
    limits = []
    for temperature in (292, 298, 500, 714):
        fit = 5.66e-11 * (temperature / 298.0) ** (-0.37)
        model = methyl_rate(temperature)
        limits.append({"T_K": temperature, "fitted": fit, "model": model, "ratio": model / fit})
    return {
        "units": "cm3 molecule^-1 s^-1",
        "reaction": "CH3 + CH3 (+M) -> C2H6 (+M)",
        "measured_bath": "He",
        "model_bath": "generic M at matched number density",
        "nist": "https://kinetics.nist.gov/kinetics/Detail?id=2002COD%2FPAY6060-6067%3A0",
        "source": "https://www.astrochem.org/nasalaw/PDF/Cody.pdf",
        "points": rows,
        "high_pressure_source": "https://pubmed.ncbi.nlm.nih.gov/25973698/",
        "high_pressure_limit": limits,
    }


def timescale(T, n_A3, radius_A=4.0):
    """Order-of-magnitude guide for an all-N2 gas at the same total density."""

    def wait(mass):
        reduced = atomic_mass / (1.0 / mass + 1.0 / 28.014)
        speed = sqrt(8.0 * Boltzmann * T / (pi * reduced))
        rate = n_A3 * 1.0e30 * pi * (radius_A * 1.0e-10) ** 2 * speed
        return 1.0e12 / rate

    return {"radius_A": radius_A, "mean_wait_ps": [wait(16.043), wait(30.070)]}
