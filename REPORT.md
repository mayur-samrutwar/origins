# Did the modeled atmosphere produce new bonds?

**Origins 0.2 · Experiment record · 18 December 2026**

[Replay the calculations](Origins.html) · [Run the code](GUIDE.md) · [Study plan and amendments](PLAN.md) · [Data sources and definitions](SOURCES.md)

**Yes, in a specific collision model.** A nitrogen atom sometimes separated the oxygen atoms in O₂, left with one of them as bound nitric oxide (NO), and released the other. The trajectory solver was given no target, directed kick, product geometry or requirement that a reaction occur. The reaction was selected in advance because suitable electronic energy surfaces exist. This is a known abiotic exchange. It does not indicate life.

**The largest outstanding problem is quantitative accuracy.** At 1,200 K the calculated rate exceeds a fit to laboratory data by a factor of 2.98. The amount of NO predicted for the shock also depends sharply on how fast energy is deposited. Treat the work as an investigation of whether specific bonds can form under a stated model. Predictions of environmental abundance remain unvalidated.

## 1 · Follow the evidence

| Calculation | What happened | Interpretation |
| --- | --- | --- |
| 4,096 N + O₂ encounters in the impulsive shock | 27 sustained close contacts, 24 first-pass products and 23 four-grid repeats | A close approach alone overcounts exchanges |
| Second potential fit | 25 repeatable products, 21 with the same oxygen as the primary four-grid set | Many individual paths agree, some change with the fit |
| Electronic checks | All 23 isolated products have negative internal energy in both basis sets | The isolated NO endpoints are bound in both calculations |
| Fresh 32,768 N + O₂ encounters | 181 initial products and 179 repeated with the same partner | 0.546%, 95% Wilson interval 0.472–0.632% for this conditional test |
| O + N₂ after an impulsive shock | 0 products in 1,024 | This sample cannot resolve a very low rate |
| Thermal O + N₂ following UV absorption | 0 products in 1,024 | This channel excludes excited or fast photofragments |
| N + O₂ after a 2 μs deposition | 22 repeats in 4,096 on two grids | Far fewer encounters are available in the cooler gas |

[Primary product table](revised/evidence/products.csv) · [Independent sample](revised/evidence/replication/heldout.json) · [Slower pulse and alternate atmospheres](evidence/transfer/results.csv)

### What was and was not simulated

We chose a plausible atmospheric scenario, modeled its light and neutral gas, and sampled **specific reactant pairs** at temperatures drawn from those calculations. We simulated their motion on published fits to quantum electronic energies. Finally, we calculated isolated fragment energies with a separate electronic-structure method. The gas mechanism already includes the NO reaction. Its chemistry determines opportunities to collide, while a separate conservative force field determines the outcome of an individual encounter. The independent checks do not establish that the assumed atmospheric rates are correct.

There is no continuous atom-by-atom path from pristine atmospheric gas through a lightning plasma to the plotted molecule. No full Miller–Urey apparatus, liquid-water cycle, amino acid assay, heredity, self-replication or biosignature detection was simulated. Early Earth had multiple possible atmospheres. These conditions differ from the deliberately reducing mixture used in the historical experiment.

### Inspect one trajectory

In [trial 248](revised/evidence/examples/shock_N_O2_248_0.05.npz), the draw corresponds to 2,661.8 K, a relative translational energy of 0.835 eV and an impact parameter of 1.088 Å on the quartet surface. The sustained close N–O contact begins at 125.7 fs. At 214.2 fs the selected N–O separation is 1.224 Å, the original O–O separation is 6.352 Å and the departing oxygen is 6.003 Å from the NO center of mass. The maximum total energy drift is 0.0000127 eV. At this geometry the triple-zeta electronic check including relative nuclear kinetic energy gives −5.666 eV against dissociation into isolated N and O.

An exchange requires at least 20 fs continuously at or below 1.55 Å, final N–O below 2.5 Å, the original pair above 2.5 Å, an outward-moving spectator at least 6 Å from the product center of mass, and negative isolated pair internal energy. Numerical gates require maximum drift no greater than 0.003 eV and total momentum component change below 10⁻⁸ u Å/fs. The exit condition treats all candidate pairs alike. The 23 accepted trajectories were also integrated with the early exit disabled and remained bound with the same partner through 1.2 ps. All nine combinations of 1.45, 1.55 and 1.65 Å with 10, 20 and 40 fs preserved these 23 matches within the checked set. See [thresholds](revised/evidence/thresholds.csv) and [continued trajectories](revised/evidence/replication/continued.csv).

### Unsuccessful and late cases

- The first two time grids cover all 4,096 cases. Fifty cases with contacts, disagreement, quality concerns or unfinished motion were also simulated at 0.025 and 0.0125 fs. Trial 1074 gave NO at 0.10 fs but returned O₂ on finer steps. It is excluded. The [match table](revised/evidence/refine/matched.csv) retains the discrepancy.
- Twenty-four cases were still unresolved on the finest grid at 1.2 ps. All resolved in separate 5 ps runs. Trial 1461 yielded one additional same-partner exchange on three corrected grids. It stays outside the primary window. Before the gradient correction the 0.05 fs run failed the energy gate.
- The independent sample used 0.05 fs for all trials and 0.025 fs for candidates and diagnostic cases. Its denominator includes all 130 unfinished trials. In the extended checks, case 17492 changed partner with time step and case 25609 was still unresolved at 10 ps. Neither increases the count. See [extension diagnostics](revised/evidence/replication/delayed.json) and [the longest trial](revised/evidence/replication/longest.csv).
- A separate quantum harmonic initialization including zero-point energy produced 24 two-grid repeats in 4,096 draws. It uses classical propagation, so it cannot establish full quantum nuclear dynamics. The classical initial ensemble remains primary.

## 2 · How the environment affects the result

The gas starts at 292.95 K and 1 bar. The [archived reference profile](https://doi.org/10.1089/ast.2016.1519) supplies the lowest-layer composition. The parcel contains mole fractions 0.10 CO₂, 0.0161 H₂O, 1.65 × 10⁻⁶ CH₄, 9.16 × 10⁻¹⁴ O₂ and the balance N₂. Trace ozone and sulfur species are excluded from the parcel. The radiation column retains the eight archived gas profiles, including higher concentrations of O₂ and O₃ aloft.

### Lightning and release

[Modern triggered-lightning measurements](https://doi.org/10.1029/2005GL025141) motivate the energy scale. We chose a reference **effective mechanical** energy per length of 1,000 J/m at a radius of 5.5 mm. The electrical-to-mechanical fraction and actual ancient waveform are unknown. An impulse is an idealization. Slower pulses are sensitivity tests and include the approximately 50 μs duration over which those measurements estimate the electrical input.

The strong cylindrical blast follows R = β(E′t²/ρ)¹ᐟ⁴. Integrating the similarity equations and energy normalization at γ = 1.4 gives β = 1.00402. Finite-duration tests use a constant power ramp with d(R²)/dt = β²√(E′(t)/ρ). Frozen Rankine–Hugoniot jumps use mixture enthalpies with temperature-dependent heat capacity. Each parcel then reacts under prescribed release pressure with a finite-Mach correction to the similarity pressure profile. The enthalpy equation includes pressure work and, where enabled, photon energy from modeled photodissociations. The pulse approximation omits a self-consistent finite-duration hydrodynamic solution, the ionized core, discharges in droplets, electron impact, nonthermal energy partition and mixing of neighboring shells.

| Deposition at 1,000 J/m and 5.5 mm | Peak temperature | Final NO mole fraction |
| --- | ---: | ---: |
| Impulse | 3,019.8 K | 2.600 × 10⁻⁷ |
| 1 μs | 3,019.8 K | 2.600 × 10⁻⁷ |
| 2 μs | 2,636.6 K | 3.923 × 10⁻⁹ |
| 5 μs | 1,627.5 K | Below 10⁻¹⁶ |
| 10 μs | 1,161.3 K | Below 10⁻¹⁶ |
| 20 μs | 851.5 K | Below 10⁻¹⁶ |
| 50 μs | 593.5 K | Below 10⁻¹⁶ |

The 1 μs case has deposited all its energy when the front arrives. The two-microsecond case yields about 66 times less NO, and the slower-pulse tail is too small for a useful quantitative comparison. The display floor is conservative. The [raw 49-case grid](evidence/pulses/grid.csv) preserves signed numerical residuals, including one small negative NO value. Above the 3,500 K chemistry limit a separate 5 mm impulsive shell at 3,549 K was [excluded](evidence/flash/excluded.json). Changing the similarity γ from 1.30 to 1.45 changes the endpoint from 3.52 × 10⁻¹¹ to 1.10 × 10⁻⁵. This structural sensitivity dominates precision in the numerical integrator.

**How common are useful encounters?** The estimated number of geometric crossings per kg integrates πb²⟨v⟩n₁n₂/ρ over release time, with b = 6 Å. The impulse gives about 9.92 × 10¹⁶ crossings/kg for N + O₂, compared with 4.28 × 10²⁶ for O + N₂. At 2 μs deposition the N + O₂ opportunities fall to 1.91 × 10¹³/kg, a factor of about 5,200. The 22 repeats in the 2 μs sample and 23 in the impulse therefore represent very different absolute opportunities. These paired samples share random indices and use different grid requirements. No statistical difference in conditional probability is inferred.

The primary gas release lasts 62.23 μs. Its peak pressure is 73.15 bar, initial front speed 2,635 m/s and final temperature about 1,188 K. A one-millisecond extension changes the NO fraction from 2.600 × 10⁻⁷ to 2.615 × 10⁻⁷ under the imposed boundary. Starting without molecular oxygen gives nearly the same NO concentration. Removing both O₂ and CH₄ gives 2.507 × 10⁻⁷. Pure N₂ gives zero NO. Oxygen remains available through CO₂ and water in the first two controls. See [gas controls](evidence/flash/reactant_controls.csv) and [sensitivity](evidence/flash/sensitivity.csv).

In the [reaction budget](evidence/refine/NO_flux_7681.csv), most net NO comes from O + N₂ and N + CO₂ pathways. The gross N + O₂ forward contribution is only 3.43 × 10¹⁴/kg, against 5.32 × 10¹⁸ NO molecules/kg at the endpoint. The targeted N + O₂ exchanges cannot validate the bulk NO prediction. A null result in 1,024 O + N₂ trajectories is compatible with the much rarer probability per crossing required by the bulk model.

### UV and the young Sun

The [stellar spectrum](https://doi.org/10.1088/0004-637X/757/1/95) covers 100–500 nm at 1 AU. We propagated a direct beam plus diffuse radiation through 100 one-kilometer layers with molecular absorption, Rayleigh scattering and reflection from a Lambertian ground. Solar zenith angle is 60° and albedo is 0.20. Photodissociation uses measured or evaluated wavelength-dependent cross sections and branching yields where available. At bins with absorption/dissociation inconsistencies, the code caps dissociation at absorption and records the corrections. The column is fixed. The calculation does not integrate atmospheric transport, long-term chemical feedback, clouds, aerosols or an evolving ocean.

| Diagnostic | Fast two-stream model | Twelve-stream check |
| --- | ---: | ---: |
| Ground 200–300 nm horizontal flux, photons m⁻² s⁻¹ | 2.613 × 10¹⁸ | 2.593 × 10¹⁸ |
| Primary OH formation, molecules m⁻² s⁻¹ | 4.294 × 10¹⁵ | 4.475 × 10¹⁵ |
| Ground-state O source after quenching, atoms m⁻² s⁻¹ | 2.442 × 10¹⁷ | 2.700 × 10¹⁷ |
| OH from O(¹D) + water, molecules m⁻² s⁻¹ | 4.605 × 10¹¹ | 5.402 × 10¹¹ |

About 38.7% of the incoming 200–300 nm horizontal flux reaches the ground in the twelve-stream calculation. Diffuse radiation is important. Refining the angular grid from eight to twelve streams changes this surface flux by about 0.007%. In the fast calculation, refining the wavelength grid from 0.1 to 0.025 nm changes primary OH by about 0.033%. Finer bins interpolate available data and cannot add missing spectral features. Maximum per-bin photon budget residuals were below 2 × 10⁻¹². These checks measure internal numerical consistency.

At eight streams, removing ozone lowers the secondary OH source from 5.397 × 10¹¹ to 2.307 × 10⁹ m⁻² s⁻¹. Primary OH changes much less. The OH channel comes from known rate coefficients in the chemical model. These are gross source rates, separate from atomistic observations of bond formation. The excited oxygen model includes competition between quenching, reaction and a nominal 110 s radiative lifetime. It omits additional minor channels, including termolecular O(¹D) stabilization, and extrapolates approximate rates in the hot parcel.

For the molecular test, source altitude is sampled in proportion to production of ground-state O including quenching, multiplied by the local N₂ fraction. We assume complete thermalization first. Nitrogen photodissociation has zero weight in these inputs. No ground-state O + N₂ exchanges were observed. The primary UV sample had 294 unfinished paths and the corresponding shock sample had 12 at 1.2 ps. All were resolved by 10 ps without an exchange. The twelve-stream reference, eight-stream ozone-free and eight-stream O₂/O₃-free repeats each gave 0 of 1,024 over 10 ps on both grids. The shared draws make these paired tests. They do not exclude other photochemical routes.

For the combined control, the optically thin surface parcel receives the two-stream actinic field, photolysis sources and associated energy. The light-minus-dark change in NO mole fraction is +2.44 × 10⁻¹⁶ with BDF and +2.83 × 10⁻¹⁷ with Radau. The two dark calculations differ by 7.07 × 10⁻¹⁶. The UV effect over this short release is unresolved. See [angular comparison](evidence/sun/angular.csv), [spectral convergence](evidence/sun/resolution.csv) and [simultaneous shock and sunlight](evidence/flash/both.csv).

## 3 · Why the absolute rate is uncertain

We sampled random orientations and flux-weighted relative velocities crossing an incoming sphere of radius 6 Å. The inward speed component has a Rayleigh distribution and both transverse components are Gaussian. This makes the squared impact parameter uniform. Thermal rotation and a classical harmonic vibration supply the initial internal motion. Adiabatic surface weights for N + O₂ are 2:4:6 for doublet, quartet and sextet. The two O + N₂ triplets receive equal weights. Classical velocity Verlet propagation uses double precision. The primary cap is 1.2 ps. Electronic transitions, tunneling, low-temperature quantum effects, energy exchange with surrounding gas and subsequent destruction of NO are absent.

From the fresh shock sample the accepted fraction is 0.546%. Dividing the integrated GRI forward reaction rate by modeled geometric crossings gives 0.346%. Evaluating the [2005 recommended rates](https://srd.nist.gov/jpcrdreprint/1.1748524.pdf#page=375) over the frozen temperature distribution gives a proxy of 0.258%. These differences motivated independent constant-temperature runs. No rate parameters were fitted to the observations.

For the benchmarks, the inferred thermal coefficient is the repeated fraction times π(6 Å)²√(8kBT/πμ), with μ the reduced mass. This assumes the incident ensemble at 6 Å represents free reactants and that all relevant offsets are covered. Each candidate was checked at 0.05 and 0.025 fs up to 5 ps. Unresolved and failed cases remain in denominators. Intervals quantify Monte Carlo variation only.

| T | Repeats | Calculated rate and 95% sampling interval | Laboratory comparison | 2005 evaluation |
| --- | ---: | ---: | ---: | ---: |
| 1,200 K | 53 / 32,768 | 2.95 [2.26, 3.86] × 10⁻¹² | 9.91 × 10⁻¹³ | 9.28 × 10⁻¹³ |
| 2,880 K | 104 / 16,384 | 1.80 [1.48, 2.17] × 10⁻¹¹ | 2.60 × 10⁻¹¹ | 1.02 × 10⁻¹¹ |

All values use cm³ molecule⁻¹ s⁻¹. At 1,200 K the [laboratory fit](https://doi.org/10.1021/jp972365k) describes N loss by O₂. At 2,880 K the comparison is an indirect flame-model inference. Neither is a measurement of a lightning parcel. There were 10 and 1 unresolved paths respectively, with no numerical quality failures. At 1,200 K the primary events all came from the doublet. Replaying all 5,463 doublet initial states with the alternate fit gave 48 repeats, 39 with the same oxygen partner as the primary fit. The alternate doublet contribution alone was 2.68 × 10⁻¹². Changing between these fits leaves the discrepancy. [Benchmark records](evidence/benchmarks) retain the case-level values.

### A closer look at the incoming atoms

The 1,200 K discrepancy led to a retrospective test on two doublet paths. We used trial 51033, the first confirmed exchange, and trial 71672, the closest nonreactive pass among resolved misses within 0.05 eV of its incoming energy. For each trial we kept the exact Cartesian geometry at five points. The initial geometry on each path defines its own zero. The oxygen bond is vibrating, so an energy difference includes that motion as well as the change in separation.

| Selected geometry | Polynomial fit | Neural fit | CASSCF, double zeta | NEVPT2, double zeta | NEVPT2, triple zeta |
| --- | ---: | ---: | ---: | ---: | ---: |
| 51033 at 1.900 Å | +0.071 | +0.119 | +0.676 | +0.435 | +0.349 |
| 51033 at 1.548 Å | −0.215 | −0.191 | +0.714 | +0.224 | −0.044 |
| 71672 at 1.900 Å | +0.253 | +0.265 | +0.789 | +0.568 | +0.499 |
| 71672 at 1.871 Å | +0.259 | +0.275 | +0.847 | +0.602 | +0.533 |

All entries are changes in potential energy in eV. Both correlated calculations put the incoming configurations at 1.90 Å higher than either fit. **One possible cause of the high simulated rate is an entrance region that is too easy to cross.** The substantial basis dependence, particularly at 1.548 Å, limits that interpretation. These selected geometries are neither a statistical sample nor a minimum-energy path. Interpolating the differences into a correction, drawing a barrier height from the maximum, or reversing an individual trajectory verdict would be premature.

A high-spin ROHF calculation initialized a nitrogen and oxygen 2p atomic valence active space. We then optimized a doublet CASSCF wave function with 11 active electrons and nine orbitals. We evaluated strongly contracted NEVPT2 corrections with cc-pVDZ and cc-pVTZ. All ten final geometries converged with ⟨S²⟩ close to 0.75. Initial orbital-selection thresholds of 0.20 and 0.40 yielded varying or larger spaces. The final 0.50 threshold returned the planned space throughout. Those preliminary outputs remain in the archive. Consistent dimension and spin do not prove perfect electronic state tracking. See [geometries](evidence/approach/geometry.csv), [double-zeta comparisons](evidence/approach/cc-pvdz_nevpt2/relative.csv), [triple-zeta comparisons](evidence/approach/cc-pvtz_nevpt2/relative.csv) and [PySCF's method description](https://pyscf.org/user/mrpt.html).

## 4 · Force correction, validation and speed

**An angular derivative failed a local check.** In both pinned NO₂ doublet source files the angular patch depends on the cosine c = (r₂² + r₃² − r₁²)/(2r₂r₃). Its derivative with respect to r₂ is 1/r₃ − c/r₂, with the analogous exchange for r₃. The supplied expressions omitted the divisor on c. A generic force test had missed the local effect near 107°. [The correction](correct.py) changes the two derivatives in build copies and leaves the energies and all fitted coefficients intact.

For 57 geometries per doublet fit, the maximum discrepancy from fourth-order centered energy differences at 0.001 Å fell from 0.270 to 1.83 × 10⁻⁶ eV/Å on the polynomial surface and from 0.237 to 8.43 × 10⁻⁶ eV/Å on the neural surface. Energies agreed exactly at the sampled geometries. The [scan](evidence/derivative_scan.csv) includes other finite-difference spacings. Repeating the full N + O₂ ensembles cleared the half-step energy problem for trial 1461 and three flags in the fresh ensemble. The four-grid primary count stayed at 23. The fresh count changed from 176 to 179. These are local findings for these pinned files.

**Electronic check.** Frozen-core UCCSD(T) calculations used cc-pVDZ and cc-pVTZ on the isolated outgoing pair and separated open-shell atoms, including relative nuclear kinetic energy in the binding verdict. The least bound triple-zeta endpoint lay 3.344 eV below dissociation. Trial 2500 required Newton convergence after an unsuccessful unrestricted HF iteration and showed spin contamination. A transferred initial density gave the same issue. A separate spin-pure ROHF starting point followed by unrestricted correlation still gave negative internal energies of −4.132 and −4.599 eV. This supports the endpoint assignment. It cannot reconstruct the transition state or validate the number of reactive paths. See [triple-zeta table](revised/evidence/triple_zeta/fragments.csv) and [spin comparison](revised/evidence/restricted.json).

**Numerical controls.** In the reference parcel the jump residual was 1.16 × 10⁻⁸ J/kg and the largest first-law discrepancy across release was 3.19 × 10⁻⁵ J/kg. The elemental mass-fraction residual was below 1.4 × 10⁻¹⁵. Increasing the diagnostic time quadrature from 241 to 7,681 samples reduced the integrated NO budget mismatch from 0.199% to 0.000195%. The reaction mechanism removes CH₃O and reactions that require it to stay within the 3,500 K upper data limit. Comparisons against the full mechanism up to 3,000 K are in the shell table. Some 300 K thermodynamic fits are slightly extrapolated at the 292.95 K starting point. Two stalled finite-pulse pilot sweeps are retained as incomplete diagnostics. A bounded Radau solver with a derivative-based Jacobian and explicit pulse breakpoints completed all 49 final cases.

| Measured operation | Median speedup on this machine | Accuracy check |
| --- | ---: | --- |
| Native Verlet versus Python on the same original forces | 1.69–1.70× for O + N₂ and 7.19–7.37× for N + O₂ | Position, velocity and energy differences below 3 × 10⁻¹³ in their native units |
| O + N₂ with unused basis computations removed | 8.67× and 9.06× | Identical values and gradients on 512 geometries per surface and matching short trajectories |
| N + O₂ with same-step pair derivatives reused | 1.21× across three surfaces | Identical values and gradients on 512 geometries per surface and matching short trajectories |
| 13 ground-albedo evaluations with a reused linear response | 6.83× | Maximum transmission change 1.55 × 10⁻¹⁵ and maximum scaled channel error 1.95 × 10⁻¹³ |

These are separate operations. They are not combined into an end-to-end speed claim. The acceleration uses no relaxed floating-point flags. See [native](evidence/forces.json), [basis](evidence/sparse.json), [pair](evidence/fused.json) and [albedo](evidence/albedo.json) timings. The albedo sweep remains a specialized benchmark. The CLI uses the optimized force paths.

**Reproducibility.** All [27 tests](evidence/tests.txt) passed on a clean build. Of 54 regenerated field and timing files, 48 matched byte for byte. The remaining six matched after dropping timing data and two added metadata flags. The [rebuild check](evidence/rebuild_check.json) covers that environmental pipeline. The molecular and electronic results were rerun after the gradient correction and verified against their stored case records. We have not demonstrated cross-platform reproducibility or experimental predictive accuracy.

## Research priority

The two incoming paths motivate a blind sample of additional geometries with a larger active space, explicit state tracking and an independent quantum reference. The sample should include nonreactive cases spanning the incident flux. The laboratory mismatch is large enough that more samples alone will not resolve it. A quantitative lightning prediction also needs measured or independently modeled energy deposition, plasma chemistry, cooling and mixing. Those uncertainties must be separated before using this framework to compare planets.
