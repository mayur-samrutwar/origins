# Stage 5 methods and reproduction

See the [protocol](protocol.md) and [frozen model](model.json). The [results](../../PIVOT.md) distinguish mechanical capture, statistical flux and the high-pressure experimental fit. All three use the same event convention. No laboratory rate enters either estimator. This is a prospective comparison to a known curve.

## Intermolecular energy

The inner surface is the [Stage 4 force-trained singlet potential](../forces/methods.md). For 28 deformed configurations from its training set we calculated a larger-basis counterpoise interaction at identical coordinates. For each, subtract both ghost-basis monomers from the dimer and remove the respective 20 Å offset. Fit only the change from aug-cc-pVDZ to aug-cc-pVTZ. The isolated methyl calculations are doublets. The dimer uses a (2,2) singlet active space, with strongly contracted [NEVPT2](https://pyscf.org/user/mrpt.html). Both the active space and the perturbation treatment are approximations.

The new correlation transform uses PySCF MP2 fitting auxiliaries. Compare seven triple-zeta cases against the conventional correlation transform, including the three pilot cases. A blocked contraction of the density-fitted CASSCF tensors consumes 32 auxiliary functions at a time. After a scratch-space failure we resumed from checkpoints. The [paired calculation](block_check.json) checks the contraction change. The raw records identify which used it. The CPU handles electronic structure. The GPU evaluates the surrogate and its analytic forces.

Let a and b be projections of the H-plane normals on the C–C axis and c their mutual dot product. The first five descriptors are f = (1, a²+b², a²b², c², abc). The basis increment uses (3.6/R)⁶ times f and the Stage 4 H–H overlap descriptor, plus an exponential with decay 3 Å⁻¹. Ridge selection uses four training folds with residuals weighted by (R/3.6)⁶. The increment turns on over 2.60–3.10 Å. The corrected interaction blends to the isolated-molecule expansion over 4.60–5.80 Å. The tail tapers to zero over 8–10 Å. All switches use 10t³ − 15t⁴ + 6t⁵, with t clipped to [0,1]. The derivative includes the switch gradients.

The long-range energy is f·Q₅/R⁵ − f·C₆/R⁶. The [axial quadrupole interaction](https://islandscholar.ca/sites/default/files/2024-12/ir_ir-batch6-1748_pdf.pdf#page=6) uses the UHF charge-density moment Q = ∫ρ(3z²−r²)/2 in the planar equilibrium frame. For the dispersion, solve the full spin-conserving TDHF linear response in the same basis. With L Lᵀ = A−B and dipole integrals D, use

    α(iu) = 2 Dᵀ L [Lᵀ(A+B)L + u² I]⁻¹ Lᵀ D
    C₆ = ∫ Tr[α_A(iu) T α_B(iu) T] du / (2π)
    T = I − 3 R̂ R̂ᵀ

Integrate from zero to infinity with mapped Gauss–Legendre quadrature. Compare 32 and 64 nodes and check α(0) with a separate finite field. The orientational average recovers the [isotropic Casimir–Polder integral](https://www.lct.jussieu.fr/pagesperso/toulouse/presentations/poster_nantes_13.pdf#page=3). We use the triple-zeta result throughout. This omits deformation-dependent moments, higher multipoles, higher dispersion terms, and explicit electronic correlation in the response. A smooth join does not guarantee accuracy in the joining region.

## Vibrating methyl

Start with the Stage 3 equilibrium geometry and Hessian. Use the three C–H length changes, deviations of opposite H–H lengths from their mean, and squared height of carbon above the hydrogen plane. Add 19 permutation-invariant terms of third through sixth order. A smooth denominator limits the correction far from the training set. The original equilibrium Hessian is unchanged. The exact terms are in [pivot_fit.py](../../pivot_fit.py).

For training, use 48 independent geometries at each of 298, 714 and 1,100 K from the prior model plus 48 perturbed, strongly bent configurations. Use 16 per group for testing. Fit all Cartesian components of frozen-core UMP2/aug-cc-pVDZ forces and energies scaled by 10 Å⁻¹. Keep each energy with its 12 derivatives during four-fold ridge selection. The independent [gradient check](gradient.json) uses centered electronic-energy differences of step 0.0001 Å for the largest force component of 16 systematically spaced examples. PySCF reported response residuals above 10⁻⁹ for the 256 gradients, reaching 4.521 × 10⁻⁸. We retained these warnings in the uncertainty assessment.

Sampling uses 48 independence Metropolis updates per draw in six internal coordinates, including the Cartesian volume factor. An [independent check](sampling.json) compares four moments with 192 updates. Both calculations are classical. There is no quantization of the methyl vibrational modes.

## Two rate calculations

**Scattering.** Draw b² uniformly on the 10 Å incident disk and the relative translational energy from the thermal flux distribution. Draw rotations uniformly and internal momenta from the Cartesian Maxwell distribution with the center-of-mass momentum removed. All controls share incident draws. The combined model uses its own Boltzmann distribution of shapes. Propagate freely with velocity Verlet until first passage, departure, a deformation guard or 4 ps. The guard is 0.40 Å C–H displacement or 0.60 Å carbon height. Replay timeouts to 24 ps separately. Use the original 4 ps window for the primary score. The coefficient is π(10 Å)² times mean relative speed times passage fraction divided by eight. The factors account for a singlet probability of 1/4 and identical-pair counting of 1/2.

**Canonical VRC-TST.** This is a restricted classical realization of the [multifaceted method](https://comp.chem.umn.edu/polyrate/210719_2000_Polyrate_17-C_Manual.pdf#page=125). The [alkyl recombination literature](https://pubmed.ncbi.nlm.nih.gov/16633594/) motivates a separate variational calculation. Our potential, surface family and integration differ from that work.

Place two pivots on each radical at C ± d n, with n the instantaneous hydrogen-plane normal. Use the shortest distance q among the four pivot pairs. On q = s, orient the chosen pivot separation along z by isotropy, translate the other molecule accordingly and include that facet only when all three alternatives are at least s away. At d = 0 count one sphere. Require s² ≥ (2.60 Å)² + 2d² to enclose the entire first-passage region. This follows from the mean squared pivot distance at fixed R being R² + 2d².

For each pair of independent thermal shapes and orientations, sum the exposed-facet weights before estimating sampling error. With μ the reduced mass, use the full flexible Cartesian metric

    G² = μ Σᵢ |∂q/∂xᵢ|² / mᵢ
    k(d,s) = (4πs²/8) √[kBT/(2πμ)] ⟨Σ_exposed G exp(−V_inter/kBT)⟩

Carbon motion and the H derivatives of the two normals both enter G. At d = 0 the speed is the relative carbon speed. There is no empirical recrossing correction. Minimize the averaged flux over d from 0 to 1 Å and feasible s up to 6 Å. Refine locally at 0.0125 Å in d and 0.025 Å in s. Replay the Metal scan in double precision. Use the double-precision optimum for a separate 32,768-draw evaluation. The intervals condition on that surface. They exclude uncertainty from model choice, the finite search family and thermal equilibration. Neither method simulates a surrounding bath or follows an energized product.

## Diagnostics after scoring

The initial summary function used the previous 8 Å disk when recomputing the geometric mean fold error. We corrected that function to use 10 Å and added an independent regression test from hit counts and the incident area. The per-temperature CSV was byte-identical before and after this change. No model or trajectory was changed.

First, an instrumented replay of each combined trajectory counts transitions into and out of the selected pivot surface. The first six recorded trajectory columns matched the original GPU results exactly. The counter samples at each integration step and can miss a short excursion. We repeated it at the smaller step on the same 2,048 paths per temperature.

Second, we used a [signed reactive flux calculation](https://ndl.ethernet.edu.et/bitstream/123456789/66636/1/9.pdf#page=42) to test the one-way approximation. This uses 8,192 fresh pairs of shapes per temperature and the same selected surfaces. On every exposed facet, use mass-weighted velocity coordinates. Draw standard Gaussian tangential components and an inward normal component with magnitude √(2X) for X drawn from the unit exponential distribution. This samples the thermal crossing distribution. Remove overall translation and integrate with both v and −v. Keep the original facet weights.

For each exposed facet, multiply the one-way weight by the indicator for reaching 2.60 Å in the inward run minus the corresponding indicator with reversed velocities. Opposite directions cancel when both reach the same destination. Sum contributions within each shape pair before calculating sampling errors. Give unresolved runs separate bounds. Replay unfinished runs at double precision for up to 24 ps. These are diagnostics with absorbing boundaries. We did not use them to adjust the VRC-TST predictions or refit the interaction.

## Reproduce from the repository root

Use Python 3.12 and the pinned requirements. Recompute the table from the saved arrays without a GPU.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python pivot_score.py runs/score
cmp runs/score/rates.csv evidence/pivot/rates.csv
sh native/build_flex.sh
sh native/build_pivot.sh
sh native/build_helium.sh
python -m unittest discover -s tests -p 'test_pivot.py' -v
```

Recompute the fixed-model tests and rates in a fresh directory. The trajectory and Metal commands require a Mac with a Metal GPU. Omit `--metal` for a CPU-only variational calculation. The CPU replay can run after all main batches finish.

```sh
mkdir -p runs/pivot
python pivot_fit.py runs/pivot/model.json
python pivot_validate.py runs/pivot/checks.json
python pivot_sampling.py runs/pivot/sampling.json
python pivot_run.py runs/pivot --kinds main half
python pivot_run.py runs/pivot --kinds cpu long
python pivot_vrc.py runs/pivot/vrc.json --metal
python pivot_score.py runs/pivot --folder runs/pivot
```

The post-score diagnostics use the frozen surfaces and inputs under `evidence/pivot`. Run the following from the repository root. The last command replays archived 4 ps timeouts on the CPU.

```sh
sh native/build_pivot.sh pivot_track
python pivot_crossings.py runs/diagnostic
python pivot_flux.py runs/diagnostic
python pivot_follow.py runs/diagnostic
```

Recompute electronic labels separately. These scripts create new files and validate the identity of cached geometries. The fixed-model commands read archived training data under `evidence/pivot`. Compare regenerated data numerically in a separate checkout before replacing any inputs. Floating-point reduction order can vary across platforms.

```sh
python -m pip install -r requirements-quantum.txt
python pivot_quantum.py runs/labels pairs reference train test --workers 1
python pivot_quantum.py runs/labels monomers train test --workers 1
python pivot_response.py runs/labels/response.json
python pivot_gradient.py runs/labels/gradient.json
```
