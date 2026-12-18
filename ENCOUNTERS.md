# Did new bonds form?

[Compare trajectories](https://mrsr.in/projects/origins/encounters) · [Measured results](evidence/encounters/results.json) · [All records](evidence/encounters)

[Follow-up with surrounding gas](BATH.md) tests whether collisions remove enough energy to prevent separation. The gas runs restart from the original incident states on a learned potential.

**The selected singlet trajectories show transient C–H and C–C bonding. Neither matched triplet made contact. No new covalent bond was apparent in the original box.** The evidence concerns isolated, selected encounters in a model atmosphere. It cannot establish atmospheric yields, stabilization, self-replication or life.

## Two different samples

1. **The original box.** We replayed the [138,681-atom trajectory](evidence/long/parcel) from its full-precision initial state and checked the final positions and velocities against the archived SHA-256. All eight pairs below 2.5 Å came from the same 1 ps run. Seven were N₂ and water. One was two waters. At closest approach the largest interfragment UHF index was 0.090. For the nearest atoms the CCSD indices ranged from 0.023 to 0.147. The maximum occurred in the water pair at 589.6 fs and 1.839 Å. We found no convincing new covalent bond in this box. [Coordinates](evidence/encounters/parcel.npz) and [electronic checks](evidence/encounters/parcel.json) preserve the molecules’ original indices. Each electronic calculation isolates a pair from its surroundings.
2. **New incoming pairs.** The [one-hour model](TIMESCALES.md#stochastic-gas-chemistry) records integer species counts and known reactions in 1 nL. It has no atom coordinates. We drew fresh, independent encounters from the reactants available at 290.5 K in the sunlit, near-surface case (0.5 km, about 0.944 bar). This link is one-way. It never labels an encounter by the products in the kinetic network. Sunlight affects the populations. These trajectories include no explicit photon, lightning discharge, third body, heat bath or cooling. [The dark run](evidence/encounters/dark) supplied zero eligible pairs in these channels.

## Electronic trajectories

We used classical nuclei with [PySCF CASSCF](https://pyscf.org/user/mcscf.html) forces, two active electrons in two orbitals, a 6-31G* basis and a 0.2 fs velocity-Verlet step. Singlet and triplet runs start with exactly the same positions and velocities. Each stays on its chosen spin surface. We did not set a target bond, steer any atom, change its speed at a handoff or relax a frame. All positions, velocities, forces, orbitals’ active occupations and bond-index matrices are [saved at every step](evidence/encounters/quantum).

| Pair and start | Spin | Time (fs) | Min gap (Å) | Peak W | Longest contact (fs) | Peak energy drift (eV) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [CH₃ + H, 8 Å](evidence/encounters/quantum/h-singlet) | Singlet | 320 | 0.833 | 0.974 | 6.6 | 0.00954 |
| [CH₃ + H, 8 Å](evidence/encounters/quantum/h-triplet) | Triplet | 320 | 2.763 | 0.006699 | 0.0 | 8.85e-05 |
| [CH₃ + H, 8 Å, wide](evidence/encounters/quantum/h-wide) | Singlet | 320 | 5.878 | 3.755e-07 | 0.0 | 0.000182 |
| [CH₃ + H, 8 Å, 0.1 fs step](evidence/encounters/quantum/h-half) | Singlet | 320 | 0.832 | 0.974 | 6.7 | 0.0024 |
| [CH₃ + H, 8 Å, CPU replay](evidence/encounters/quantum/h-long) | Singlet | 1000 | 0.803 | 0.9845 | 8.0 | 0.0119 |
| [CH₃ + CH₃, 8 Å](evidence/encounters/quantum/direct-singlet) | Singlet | 460 | 1.242 | 1.312 | 22.2 | 0.00153 |
| [CH₃ + CH₃, 8 Å](evidence/encounters/quantum/direct-triplet) | Triplet | 460 | 3.310 | 0.007679 | 0.0 | 0.000376 |
| [CH₃ + CH₃, 3 Å](evidence/encounters/quantum/cc-singlet) | Singlet | 160 | 1.288 | 1.278 | 27.8 | 0.00171 |
| [CH₃ + CH₃, 3 Å](evidence/encounters/quantum/cc-triplet) | Triplet | 160 | 2.896 | 0.02696 | 0.0 | 0.000531 |
| [CH₃ + CH₃, 3 Å, 0.1 fs step](evidence/encounters/quantum/cc-half) | Singlet | 100 | 1.288 | 1.277 | 25.3 | 0.000328 |

**What W means.** For spin-summed density D and overlap S, we compute P = S¹ᐟ² D S¹ᐟ². The [Wiberg index in a Löwdin basis](https://www.faccts.de/docs/orca/6.1/manual/contents/spectroscopyproperties/population.html) sums PᵢⱼPⱼᵢ across orbitals on opposite atoms. A rise from near zero toward one supports shared-electron bonding. The value depends on basis and electronic method. Its peak and a geometric contact duration answer different questions. Neither proves survival.

**CH₃ + H.** We inspected the first trial with incoming offset ≤1.5 Å (17, offset 0.893 Å, relative energy 0.1028 eV) and the first with offset ≥4 Å (1). These are diagnostics chosen by geometry. The singlet in trial 17 made nine brief contacts in 320 fs. A [larger active space](evidence/encounters/valence.json) with eight electrons in 8–9 orbitals and cc-pVDZ gave W below 10⁻⁹ at launch and 0.911 at first contact. A separate [frozen-core CCSD density](evidence/encounters/check-h-singlet.json) gave 0.929 against 0.941 on the first frame at or below 1.15 Å. In the 1 ps CPU replay, the largest distance difference over the first 320 fs was 3.56 × 10⁻⁶ Å. The incoming H crossed the geometric threshold 51 times in 1 ps. The index ranged from 0.754 to 0.959 during the final 50 fs and ended at 0.835 with C–H at 1.603 Å. The pair remained associated but vibrated across the distance threshold. The longest 8.0 fs contact is not the lifetime of the electronic bond.

**Two CH₃ radicals.** The selection rule takes the first inward 3 Å C–C crossing on the 2 fs saved grid, breaking ties by trial index. Trial 53 (offset 1.426 Å, relative energy 0.1257 eV) first passed at 294 fs. We branched at the [preceding frame](evidence/encounters/cc_start.json), 292 fs and 3.025 Å. The singlet’s longest contact was 27.8 fs. Its first frame below 1.55 Å gave [CCSD W = 1.047](evidence/encounters/check-cc-singlet.json) against 1.101 on the trajectory. These are single-point checks on compact configurations. The CCSD matrices use the PySCF one-particle density without orbital-response terms. [Method](https://pyscf.org/user/cc.html) · [Density convention](https://pyscf.org/pyscf_api_docs/pyscf.cc.html)

**A handoff error.** Evaluating the same quantum Hamiltonian at the original 8 Å launch and the learned model’s 3 Å frame reveals an increase of **0.532 eV** in total classical energy along that approach. This is much larger than the integration drift. We kept that branch for comparison and repeated the entire approach from 8 Å on quantum forces. In that direct run W rose from 3.8 × 10⁻¹¹ to 1.312. The carbons made two contacts lasting 22.0 and 22.2 fs. At 365.2 fs and 1.547 Å, [CCSD gave 1.028](evidence/encounters/check-direct-singlet.json) and the trajectory gave 1.085. The singlet ended at 2.412 Å with W = 0.609. The triplet never came closer than 3.310 Å. The carbon result therefore survives removal of the handoff in this one trial, with a different trajectory and contact times.

At 8 Å the singlet totals for CH₃ + H and CH₃ + CH₃ were 0.300 and 0.416 eV above our respective [separated neutral references](evidence/encounters/separation.json). Both have enough total energy for dissociation in this classical model. The references use a planar methyl radial minimum and a separate 18 Å supermolecule check initialized with neutral-fragment orbitals. The two estimates agree within 0.000006 eV. A default guess alone found a much higher state for CH₃ + H at 18 Å. Both guesses agreed at the actual trajectory launches. These comparisons omit zero-point energy, tunnelling, spin transitions, much of the electron correlation and environmental stabilization.

## How the sampling works

- [Replay the clock](long_time.py) from its hash-checked event history. For each interval of duration Δt, weight a distinct pair by Δt Nₐ Nᵦ or identical partners by Δt N(N−1)/2. Include the interval after the last event. Uniformly draw the incident time within the selected interval. The four channels were chosen for study and have equal sample sizes by design. Pooling them gives no atmospheric probability.
- [Draw](encounters.py) 512 trials per available channel with seed 420. The relative speed density at a crossing is the Maxwell speed density times speed, normalized. Thus E/kT has a gamma distribution of shape 2 and scale 1. For [uniform incident area](https://pmc.ncbi.nlm.nih.gov/articles/PMC10540288/), sample b = 8√U Å with uniform U in [0,1). Orient the fragments independently. Use classical harmonic displacements, Maxwell velocities and remove fragment translations before adding the relative flight. Start on the 8 Å centre-of-mass sphere. Every interfragment atom separation exceeds 5.2 Å at launch.
- [Screen](native/scatter.py) each pair in isolation for 1.5 ps with all eight [ANI-1xnr networks](https://www.nature.com/articles/s41557-023-01427-3). This fitted model has no spin label. Every 0.2 fs, inspect every atom pair. Enter a new contact at ≤1.20 times the sum of covalent radii and leave above 1.35. Report the longest uninterrupted interval from first to last included sample. A trial passes at ≥50 fs. Quarantine any geometry violating the existing [short-distance guard](native/run.py).

| Incoming pair | Completed | Below 2.5 Å | ≥50 fs | Stopped | Peak force spread (eV/Å) |
| --- | ---: | ---: | ---: | ---: | ---: |
| CH₃ + O | 509 | 225 | 222 | 3 | 11.05 |
| CH₃ + CH₃ | 512 | 128 | 65 | 0 | 2.65 |
| CH₃ + H | 512 | 71 | 71 | 0 | 15.27 |
| CH₄ + OH | 512 | 223 | 191 | 0 | 5.01 |

Numbers count trials once. Oxygen trials 244, 473 and 485 stopped. The 549 flags are geometric candidates only. The largest vector standard deviation across networks was 15.27 eV/Å. That level of disagreement warrants a separate calculation.

## Attempts to falsify the screen

**Timestep.** [Regrouping](evidence/encounters/mixed.json) the first 64 trials of every channel into one GPU batch changed zero 50 fs classifications at the same step. A 0.1 fs step changed four individual decisions in that subset even though the total stayed fixed. The [full 12,800-atom batch](evidence/encounters/regrouped.json) kept all 2,048 trials isolated. At 0.2 fs it reproduced every longest interfragment contact duration and the same three stops. At [0.1 fs](evidence/encounters/refined.json) all 2,048 completed, including those three. Among 2,045 comparable trials, 532 passed at both steps, 17 lost the flag and 13 gained it. The three previously stopped trajectories all passed at the finer step. Median peak drift improved by a factor of 3.90–4.04 across channels. Counts alone conceal the changes. For the hydrogen quantum trajectory a half step reduced peak energy drift from 0.00954 to 0.00240 eV. Its longest contact changed from 6.6 to 6.7 fs and its largest matched distance difference was 0.0461 Å. The 3 Å carbon branch matched within 0.00030 Å over the **first 100 fs**. The 8 Å carbon launch and the hydrogen extension beyond 320 fs have no half-step replication.

**Electronic state.** The [fixed-frame audit](evidence/encounters/vertical) takes the first three qualifying trial IDs and the first clear miss in each channel. It checks the incoming frame and the saved frame at or immediately before 50 fs into the longest episode of the first qualifying atom pair, or the closest central atoms for a miss. This tests geometries only. With [unrestricted Hartree–Fock](https://pyscf.org/user/scf.html) one default singlet initialization gave a spurious W of 0.998 for carbons 5.51 Å apart. Opposite fragment spins found a lower energy with W ≈ 0.00003, consistent with spin-adapted CASSCF. Two failed hydrogen UHF initializations remain in the record. For CH₃ + O we used separate doublet and quartet checks, including three-root state-averaged CAS(5,4) with individual root densities after a single-state attempt failed. We did not integrate quantum trajectories for oxygen or hydroxyl.

**Energy budget.** All 191 methane and hydroxyl flags paired an O–H approach with a stretch of the same hydrogen’s original C–H bond. The hour model counted 6,611 corresponding reactions against about 1.68 billion estimated 8 Å crossings (integrated pair count × πR² × mean relative speed / volume). That scale differs sharply from 191/512. The two counts measure different things. We never feed a geometric flag back as a rate.

For the first three flagged methane trials we located the nearest saved frame to the first change in which heavy atom was closer to that H. We compared [UCCSD(T)/cc-pVDZ](evidence/encounters/check-hydroxyl.json) potential energy there with the same method’s incoming energy **plus all incoming kinetic energy**. The excesses were +0.278, +0.294 and +0.427 eV. The same comparison with [aug-cc-pVDZ](evidence/encounters/diffuse.json) gave +0.103, +0.182 and +0.277 eV. The magnitudes are basis-sensitive. The sign held for all three tests. The learned paths therefore fail this classical energy check within the stated methods. The test cannot exclude a different path, tunnelling or a different electronic description. Calculations freeze heavy-atom 1s cores. When ordinary CCSD iterations stalled, a Krylov solve reduced the same amplitude residuals and a final CCSD iteration checked convergence.

## Speed and accuracy

- Metal batches disconnected systems with separate neighbour lists and energy reductions. In two M3 Pro comparisons, batching 64 geometries per call gave [26.7×](evidence/encounters/precision.json) and [46.3×](evidence/encounters/batching.json) the throughput of single-pair GPU calls for the same 256 force evaluations. This is a kernel workload comparison. It excludes sampling, quantum chemistry and writing files. All 1,559 contacts matched. The largest force-component difference was 8.11 × 10⁻⁶ eV/Å. Against double-precision TorchANI the RMS component errors were 1.51 × 10⁻⁶ for serial and 1.58 × 10⁻⁶ eV/Å for batched evaluation. The GPU uses binary32 arithmetic. Raw device timing counters in three original screen files exceed elapsed time and are invalid. Comparisons use elapsed wall time only.
- The [Metal electronic kernel](native/fock.metal) uses split high/low floats and compensated summation. It builds Coulomb and exchange matrices during unrestricted SCF and in the primary CASSCF gradients. CPU double precision checks the GPU results at a tolerance of 2 × 10⁻¹⁰ hartree. Across the primary trajectories 22,014 GPU builds gave a maximum matrix discrepancy of 1.92 × 10⁻¹³ hartree. PySCF on CPU supplies integrals, orbital optimization, configuration interaction and the rest of each force. Half-step, extended hydrogen and coupled-cluster checks run on CPU.
- [Reusing derivative integrals](native/derivatives.py) within each geometry reduced four gradient timings by a factor of [1.88](evidence/encounters/gradient.json). Maximum component change was below 8 × 10⁻¹³ eV/Å. One central finite difference per case agreed within 6.6 × 10⁻⁸ eV/Å. No integrals are reused between geometries. These timings are machine-specific.
- In a [four-trajectory benchmark](evidence/encounters/workers.json) two concurrent workers took 43.8 s and a single worker took 57.7 s including worker startup. The 6 fs traces matched exactly for positions, velocities, forces, energies and W. Other calculations shared the machine. Use the optional `--jobs 2` flag to run pairs concurrently.

## Reproduce

From the repository root, verify the archive on CPU or run a fresh calculation on Apple Silicon with Xcode command-line tools. The full calculation takes substantial time. The saved report corresponds to the default sample size, seed, durations, coverage of all four channels and both selected pairs.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-quantum.txt
python verify.py
python -m unittest discover -s tests
python encounter_report.py
```

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
sh native/build.sh
sh native/build_fock.sh
python native/fetch_model.py build/ani-1xnr
python linked.py evidence/long/hour build/ani-1xnr runs/linked --jobs 2
python encounter_report.py --root runs/linked --compact runs/linked/screen
python native/replay_contacts.py build/ani-1xnr evidence/long/parcel runs/linked/parcel.npz
python native/parcel_audit.py evidence/long/parcel runs/linked/parcel.npz runs/linked/parcel.json
```

The linked command writes an inventory and, for electronic runs, a report of all available trajectories. The separate report command enforces complete coverage by default. Use `--available-only` to summarize a smaller electronic run. Use `--screen-only --no-refinement` for a quick screen. Pass `evidence/long/dark` and a fresh output folder to exercise the no-reactant control. Smaller runs can lack qualifying frames. Original-box replay requires the archived device and matching arithmetic. The [recorded screen](evidence/encounters/screen) contains every trial summary and selected full-precision traces at 2 fs intervals. Fresh runs keep all screen frames on disk. The [viewer](encounter_view.py) offers a rounded CSV of the plotted samples. Blanks mean no saved value at that time. Use the arrays for full precision.

Optional checks after a full linked run use the same weights and incoming states.

```sh
python check_workers.py evidence/encounters runs/workers runs/workers.json
python native/mixed.py build/ani-1xnr runs/linked/incoming runs/linked/mixed.json
python native/mixed.py build/ani-1xnr runs/linked/incoming runs/linked/regrouped.json --first 512 --dt 0.2
python native/verify_trials.py build/ani-1xnr runs/linked/incoming runs/linked/screen/oxygen runs/linked/batching.json
python native/check_derivatives.py runs/linked/incoming runs/linked/cc_start.json runs/linked/gradient.json
```

For the optional `--double` comparison install the [TorchANI validation requirements](native/README.md) in a separate environment.
