"""Layer-mean actinic flux for weak absorption, including scattering."""

import math

import numpy as np

from .solar import MD


# For a layer of total optical depth tau let x measure fractional depth, b=tau/mu
# and z2=absorption*tau/MD**2. The diffuse sum U=down+up satisfies
# U'' - z2 U = -scattering*b*D_top exp(-b x)/MD. Integrate with its known
# endpoint values. The homogeneous contribution uses tanh(z/2)/z. The
# Dirichlet Green function integrated over the receiving depth is
# (x-x^2)/2 + z2*(-x+2x^3-x^4)/24 + O(z2^2).
def mean_intensity(a, r, mu, beam, boundaries):
    tau = a + r
    z2 = a * tau / MD**2
    b = tau / mu
    small = b < 0.5
    j = np.empty_like(b)
    if np.any(small):
        # Integrate b*exp(-b*x) times the two polynomials without cancellation.
        x = b[small]
        p = q = 0.0
        for n in range(12, -1, -1):
            f = (-1.0) ** n / math.factorial(n)
            p = p * x + f / (2 * (n + 2) * (n + 3))
            q = q * x + f * (-1 / (n + 2) + 2 / (n + 4) - 1 / (n + 5)) / 24
        j[small] = x * (p + z2[small] * q)
    if np.any(~small):
        x = b[~small]
        e = np.exp(-x)
        m1 = -np.expm1(-x) / x - e
        m2 = 2 * m1 / x - e
        m3 = 3 * m2 / x - e
        m4 = 4 * m3 / x - e
        j[~small] = (m1 - m2) * 0.5 + z2[~small] * (-m1 + 2 * m3 - m4) / 24
    return (
        beam * (-np.expm1(-b) / tau + r * j / MD**2)
        + boundaries * (0.5 - z2 / 24 + z2 * z2 / 240) / MD
    )


def repair(p, ab, ray, mu):
    weak = (ab > 0) & (ab < 1.0e-6) & (ab * (ab + ray) < MD**2 * 1.0e-5)
    if np.any(weak):
        u = p["down"] + p["up"]
        mean = mean_intensity(
            ab[weak], ray[weak], mu, p["direct"][1:][weak], (u[1:] + u[:-1])[weak]
        )
        p["lost"][weak] = ab[weak] * mean
