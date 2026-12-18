# Energy-resolved methyl capture

[Protocol](protocol.md) · [Computed energies](surface.jsonl) · [Diagnostics](results.json) · [Pressure test](pressure.csv)

## Electronic energies

Each point fixes the two ground-state planar methyl geometries at a given carbon separation. Relative orientations are sampled once and reused along the radial coordinate. Methyl symmetry permits either face and a twist modulo 120°. Additional diagnostic geometries carry zero weight in the sampled average. No radial point is a steered molecular trajectory.

A triplet ROHF solution seeds the two singly occupied orbitals. We solve for a pure singlet with CASSCF(2,2) and add [strongly contracted NEVPT2](https://pyscf.org/user/mrpt.html). Each doublet fragment has one electron in one active orbital. We compute the interaction as pair minus both fragments, evaluated in the same basis including ghost centers. A residual offset at 20 Å is subtracted at every radius. The residual was 0.022 cm⁻¹ for cc-pVDZ and 0.029 cm⁻¹ for aug-cc-pVDZ. The main grid uses cc-pVDZ.

The pair and two counterpoise calculations share the geometry and basis functions. Their two-electron integrals can therefore be reused. Nuclear charges and one-electron terms are recomputed. [Three replays](replay.json), including separate integral builds with tighter solver tolerances, differ by at most 0.00036 cm⁻¹. The ratio of median times with separate and shared integrals was 1.26 on a busy CPU. The small sample cannot establish a general speedup.

## From interaction energies to rates

This is a restricted classical variational transition-state calculation. For context, [Zheng, Zhang & Truhlar (2008)](https://doi.org/10.1021/jp806617m) used multiple pivot points and considered energy and angular momentum resolution. Here the dividing surface is a sphere of fixed center separation R. Angular momentum is integrated over. Vibrations are spectators on approach. There is no fitted transmission factor.

Let θ be kBT in cm⁻¹. Express interaction V and available energy E in the same units, with R in Å. Eight quadratic momenta lie tangent to a surface, two for relative orbital motion and six for the rotors. Their integrated flux factor is

$$G_R(E)=R^2\left\langle\frac{\max(E-V(R,\Omega),0)^4}{24}\right\rangle_\Omega,\qquad G(E)=\min_R G_R(E).$$

The minimum applies to the full average at each E. Choosing a separate radius for each orientation gives a different, overly restrictive calculation. The orientation mean uses all samples with equal weights. Only initially unbound pairs, E ≥ 0, supply incoming flux.

Let $H=100hc$, $\mu$ be the reduced methyl mass and $A=(\pi/8)10^{-20}\sqrt{8H/(\pi\mu)}$. The 1/8 accounts for identical pairs and singlet probability. For a free fixed sphere this construction yields the analytic rate $\pi R^2\langle v\rangle/8$ in consistent length units. A second check is the canonical single-surface rate $A\sqrt{\theta}\min_R R^2\langle \exp(-V/\theta)\rangle$. This is an upper comparison for the energy-resolved result.

On the [Stage 1 grid](../ethane/methods.md), convolve G with the two methyl vibrational state counts to get F. For midpoint energies $E_j$ and spacing Δ, normalize $F_j \exp(-E_j/\theta)$ to get the incoming distribution. The thermal coefficient in m³/s is

$$k_\infty=\frac{A\Delta\sum_j F_j\exp(-E_j/\theta)}{\theta^{9/2}Q_{\rm vib}^2}.$$

The breakup clock must use the same F. With $\lambda_1=h/\sqrt{2\pi\mu H}$, methyl and ethane rotational factors $r_A,r_D$, threshold bin s and product density g, the clock is

$$k_{d,j}=\frac{A(2r_A)^2\Delta F_j}{\lambda_1^3 r_D\Delta^{3/2} g_{s+j}}.$$

It has no remaining temperature dependence. Retain the original helium scattering operator and solve for first cooling below threshold before breakup. The [new code](../../capture_rates.py) imports the same linear solver. Its entrance flux and reverse rates contain no experimental coefficient.

## Interpretation

The sampled grid estimates a flux. It contains no bond trajectories. Spin changes, recrossings after capture, fully flexible fragments, a full-valence active space and explicit angular-momentum constraints are absent. A nominally better match obtained by omitting counterpoise would offer no independent justification for that choice. Both wave function and basis choices require further checks.
