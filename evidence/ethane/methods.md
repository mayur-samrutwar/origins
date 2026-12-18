# Methyl association model 1

[Results and reproduction](../../ETHANE.md) · [Protocol](protocol.md) · [Molecular inputs](molecules) · [Solver](../../ethane_model.py)

This is a one-well statistical model with quantum chemistry inputs. It treats dilute thermal gases. It does not integrate a methyl collision on a reactive electronic surface. Every predicted rate is independent of the published reaction coefficient in the gas network. The [scorer](../../ethane_score.py) imports that network separately.

## Isolated molecules

[PySCF](https://pyscf.org/) 2.15.0 optimizes planar CH₃ and staggered C₂H₆ in symmetry coordinates at frozen-core MP2/cc-pVDZ. Centered differences of analytic gradients with 0.002 Å displacements along every Cartesian direction give the mass-weighted Hessian. After projection of translations and rotations, all six methyl modes and all 18 ethane modes are real and positive. The methyl unrestricted Hartree–Fock reference has ⟨S²⟩ ≈ 0.762. Frozen-core CCSD(T)/cc-pVDZ energies and unscaled harmonic zero-point energies give the two-fragment limit 29,615 cm⁻¹ above the ethane ground state.

The MP2 gradient response solver issued Krylov residual warnings up to 1.57 × 10⁻⁸ for a 10⁻⁹ request. The [half-step rerun](fine_modes) changed frequencies by at most 0.027 cm⁻¹ and the threshold by 0.068 cm⁻¹. Neither changed the integer bins on the primary grid. This check cannot rule out shared electronic-structure errors. The model neglects anharmonicity, explicit hindered rotation, spin transitions, angular momentum selection and alternative products.

## Capture and breakup

Use SI units for collision mechanics. For the internal energies below, Δ is the grain size in cm⁻¹ and θ is kBT expressed in cm⁻¹. The angular average of the finite-field HF/aug-cc-pVDZ polarizability and the orbital ionization proxy I give the single-oscillator London coefficient in atomic units,

$$C_6 = \frac{3}{2}\alpha_x\alpha_y\frac{I_x I_y}{I_x+I_y}.$$

The maximum centrifugal barrier of the isotropic potential −C₆/R⁶ gives a capture cross section $3\pi[C_6/(4E)]^{1/3}$ at relative kinetic energy E. Maxwell averaging with relative mass μ gives

$$K(x,y,T) = 3\pi \left(\frac{C_6}{4k_BT}\right)^{1/3}\sqrt{\frac{8k_BT}{\pi\mu}}\,\Gamma(5/3).$$

For two identical unpolarized methyl doublets take $k_\infty=K/8$, from the unordered pair factor 1/2 and singlet fraction 1/4. Every singlet capture enters the well. There is no entrance recrossing correction. The bath collision frequency is $Z=PK(\mathrm{C_2H_6},M,T)/(k_BT)$ for bath pressure P in Pa. We apply the same dispersion approximation to both capture and bath collisions. Its use at short distances and at high densities is uncertain.

Let $v_X$ denote harmonic state counts accumulated at rounded vibrational frequencies and let ∗ denote discrete convolution. The weights $W_a(i)=\Gamma(i+a)/[\Gamma(a)\Gamma(i+1)]$ satisfy $W_a*W_b=W_{a+b}$. For A = CH₃ and D = C₂H₆, the product density factor is $g=v_D*W_{3/2}$. The rigid-rotor prefactor for each species is $r_X=\sqrt{\pi}/(6\sqrt{A_X B_X C_X})$ from its three rotational constants and rotational symmetry number six.

For excess energy grain j define $d=3+5/3$ and $F=v_A*v_A*u$ with $u_j=(j+1/2)^{d-1}/\Gamma(d)$. The two rotors supply three quadratic pairs, and the capture-weighted relative motion supplies 5/3. Normalize $F_j\exp[-(j+1/2)\Delta/\theta]$ to obtain the initial distribution f. For $s=\mathrm{round}(D_0/\Delta-1/4)$ the breakup rate from grain s+j follows by equating the canonical entrance flux and equilibrium reverse flux grain by grain,

$$k_{d,j}=\frac{k_\infty(2r_A\theta^{3/2})^2(\Delta/\theta)^d F_j}{\lambda_\mu^3\, r_D \Delta^{3/2} g_{s+j}},\qquad \lambda_\mu=\frac{h}{\sqrt{2\pi\mu k_BT}}.$$

Use k∞ in m³/s here. The factor 2 for each radical is its electronic degeneracy. All T dependence cancels for a given grain. This is a statistical rate, without a computed dynamical transmission coefficient.

## Reversible cooling and heating

In grain i, sample the energy k of one pair of internal quadratic momenta with probability $(v_D*W_{1/2})_{i-k}/g_i$. Sample the incoming gas energy y with probability $W_b(y)z^y(1-z)^b$, where $z=\exp(-\Delta/\theta)$ and $b=5/3$. Redistribute S = k+y. The probability of returning k′ to those internal momenta is $W_b(S-k')/W_{1+b}(S)$ for 0 ≤ k′ ≤ S. The outgoing grain is i−k+k′. This assumed redistribution conserves the combined energy and permits heating. Its strength has no calibration against ethane–helium scattering.

The solver averages those probabilities by Gauss–Jacobi quadrature and FFT convolution. Let Q retain only transitions among grains above threshold, and let c contain the one-collision probabilities of falling below it. The first-passage probability vector p and the measured-unit estimate are

$$[\mathrm{diag}(k_d)+Z(I-Q)]p = Zc,\qquad k(T,P)=10^6 k_\infty f^{\mathsf{T}}p.$$

Breakup and upper-edge losses yield no credit. Zero pressure gives zero collisional stabilization. A [second calculation](../../ethane_survival.py) removes the absorbing lower threshold and propagates the full grid to estimate population below threshold after a delay. It was designed after inspecting the comparison and has no effect on the score.

## Numerical checks and speed

- Across 182 forecasts, maximum row normalization error was 5.8 × 10⁻¹³ or less. Estimated upper-edge loss from in-grid starts was below 3.1 × 10⁻¹². This bound excludes the incoming distribution beyond the grid. Extending the excess window from 40 to 48 kBT changed primary rates by less than 8 × 10⁻¹⁰ in relative terms.
- Halving Δ from 10 to 5 cm⁻¹ changed primary rates by at most 0.89%. The [tests](../../tests/test_ethane.py) independently enumerate a small collision kernel, check equilibrium reversibility, verify the isolated dissociation rates at two temperatures and compare the time propagation with a small matrix exponential.
- For repeated pressures the reversible kernel can be symmetrized with the square root of the equilibrium weights. A generalized eigendecomposition reduces each later pressure to a weighted sum of $Z/(Z+\lambda_i)$. At 305 K the median wall time for 64 helium pressures between 0.6 and 600 Torr fell from 0.760 s to 0.183 s on this ARM64 CPU with one numerical thread. The three trials included kernel construction in each approach and diagonalization in the accelerated version. Maximum relative difference was 9.55 × 10⁻¹⁵. The gain applies to pressure sweeps at one temperature. No GPU or browser timing enters this comparison.

[Full numerical audit](audit.json) · [Time-dependent calculation](survival.json) · [Archived measurements and predictions](comparison.csv)
