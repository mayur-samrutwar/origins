# Can the surrounding gas stabilize a new bond?

[Explore the measurements](https://mrsr.in/projects/origins/encounters#bath) · [Results](evidence/bath/results.json) · [Raw data](evidence/bath) · [Try another potential](#test-another-potential)

**No stabilization was confirmed.** The two incoming pairs sometimes stayed close even in vacuum. In the first run, only 10 of 512 gas samples started out of interaction range, entered it and cleared it again by the end. All ten retained enough energy for the original radicals to separate on the mean learned potential. This leaves delayed breakup and later cooling unresolved.

## What we measured

We used the same starting coordinates and velocities as the [two electronic trajectories](ENCOUNTERS.md) from 8 Å. Trial 17 contains CH₃ + H and trial 53 contains CH₃ + CH₃. Each has 256 independent gas environments and one vacuum control. These are two selected incoming states. They cannot give a reaction probability, atmospheric yield or evidence of life.

| Pair | Within 5.2 Å | Within 3 Å | Complete samples | Outside range at end | Smallest final excess |
| --- | ---: | ---: | ---: | ---: | ---: |
| CH₃ + H | 26 | 14 | 7 | 248 | +0.298 eV |
| CH₃ + CH₃ | 19 | 10 | 3 | 245 | +0.356 eV |

The table uses the [0.2 fs run](evidence/bath/primary). Each row counts samples, regardless of how many times a gas molecule returned. Twenty samples started within range, 19 finished within range and four did both. The remaining 467 never entered range. The smallest excess includes all samples outside range at the end. Only complete samples support a before-and-after energy comparison.

**Example.** In sample 209 the pair lost 0.0474 eV of internal energy, or 0.0457 eV more than the vacuum control. The pair gained 0.0264 eV of translational energy. The gas gained 0.0207 eV. The largest whole-cell drift was 0.0031 eV. Treating the entire internal loss as heat delivered to the gas would overstate the effect.

## Did the result survive a smaller time step?

We repeated **all 512 samples and both vacuum controls** at 0.1 fs from byte-identical starts. The [finer run](evidence/bath/half) reached the same 45 samples within 5.2 Å. Eleven finished a complete encounter, including the original ten. None passed the stabilization screen. Of the 494 samples outside interaction range at the end, the lowest excess energy was +0.298 eV for CH₃ + H and +0.304 eV for CH₃ + CH₃. The 18 still interacting have no assigned final excess.

| Measurement | 0.2 fs | 0.1 fs |
| --- | ---: | ---: |
| Largest whole-cell energy drift across samples | 0.0320 eV | 0.0076 eV |
| Closest gas approach in sample 209 | 2.339 Å | 2.030 Å |
| Sample 209 internal loss relative to vacuum | 0.0457 eV | 0.0992 eV |
| Sample 209 energy gained by gas | 0.0207 eV | 0.0375 eV |
| Sample 209 final excess | +0.356 eV | +0.304 eV |

**The size of the cooling effect did not converge.** Two of the ten shared complete samples changed the sign of their vacuum-adjusted loss. Over all ten, the mean absolute change was 0.0085 eV. Re-evaluating the isolated gas and tagged atoms separately in CPU double precision at both endpoints agreed with the recorded losses and gas gains to within 1.6 × 10⁻⁶ eV in both runs. This checks the arithmetic at given coordinates. It does not ensure that different time steps produce the same coordinates.

## Where the potential fails

We selected the closest compact configuration within 3 Å for each reactant pair, gas species and availability of a complete sample, using only the 0.2 fs run. All original C–H distances had to lie between 0.85 and 1.40 Å, including the incoming H when present. C–C had to lie between 1.25 and 1.85 Å when present. This avoids applying a restricted closed-shell calculation to widely separated radicals. It does not guarantee a good single-reference state.

| Sample | Gas | Closest gap (Å) | Learned (eV) | MP2 (eV) | CCSD(T) (eV) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 321 | H₂O | 1.662 | −0.041 | +0.235 | +0.269 |
| 59 | N₂ | 2.153 | +0.030 | +0.080 | +0.108 |
| 74 | N₂ | 2.165 | +0.056 | +0.067 | +0.101 |
| 374 | N₂ | 2.281 | +0.052 | +0.089 | +0.126 |
| 209 | N₂ | 2.339 | +0.080 | +0.082 | +0.130 |

[Interaction energies](evidence/bath/primary/electronic.json) subtract the energies of the target and gas molecule separated without internal relaxation. Each check isolates that pair. The electronic calculations use counterpoise corrections, density-fitted all-electron MP2/aug-cc-pVDZ and frozen-core CCSD(T)/cc-pVDZ with PySCF. A second MP2 calculation uses cc-pVDZ. These are finite-basis estimates. The absolute discrepancy from CCSD(T) averages 0.111 eV across these five selected configurations. It is not a direct uncertainty on the transferred energy.

Energy and force answer different questions. In sample 321 the interaction energy changed sign between methods, yet the gas felt an outward force in both calculations. The component along the line between fragment centers of mass was +0.901 eV/Å in the learned model and +1.120 eV/Å in all-electron MP2/cc-pVDZ. [Analytic gradients](evidence/bath/primary/forces.json) include the ghost centers. PySCF warned that some response residuals exceeded 10⁻⁹. Independent central differences of counterpoise energies at ±0.0002 Å agreed with all five radial forces within 2.0 × 10⁻⁷ eV/Å. These offline checks never affect the dynamics.

**A second set of geometries.** Applying the same selection to the [0.1 fs run](evidence/bath/half/electronic.json) yielded five different snapshots, with a mean absolute energy difference of 0.041 eV from CCSD(T). The model was unchanged. In sample 321 the finer trajectory brought water to 1.929 Å. Both estimates were positive there, +0.020 and +0.047 eV. In sample 209, which showed the largest apparent cooling, the learned, MP2 and CCSD(T) values were +0.230, +0.232 and +0.295 eV. These snapshots share initial conditions with the first set. They are not independent validation data.

## Physical assumptions

- The [background](evidence/long/parcel/summary.json) is one possible near-surface atmosphere at 290.5 K and 0.94355 bar. Each 69.80 Å periodic cube contains eight randomly drawn gas molecules plus a chosen incoming pair. The **background alone** has the ideal-gas number density. The pair is conditioned to be present. Its abundance and the pressure of the complete tiny cell do not represent bulk air.
- The sampled background contained 3,640 N₂, 392 CO₂, 64 H₂O and zero CH₄. Methane was allowed at 1.65 ppm. The four species omit about 10⁻¹¹ of the prescribed mixture. Positions are uniform with an initial 2.7 Å intermolecular exclusion. Twelve placements were redrawn. Orientations, harmonic displacements and thermal velocities were sampled independently of the dynamics. The target center-of-mass frame includes a random thermal drift of the gas.
- [Metal](native/reactive.mm) evaluates all eight ANI-1xnr models throughout each trajectory. The mean force propagates classical nuclei. These trajectories have no spin resolution. No trajectory switches from a quantum potential. No thermostat, velocity rescaling, photon, discharge, artificial third-body collision or product restraint is applied. The vacuum controls have the same periodic boundary conditions.
- A simple collision estimate at this number density, treating the gas as nitrogen with a 4 Å collision distance, gives about 109 and 130 ps per encounter for thermal compact targets of the two masses. This estimate uses the thermal relative speed and a geometric cross section. It is not the simulated 5.2 Å atom-to-atom cutoff. Small periodic cells can admit repeated encounters with the same molecule.
- The model has finite range. We count the minimum distance between any tagged atom and any gas atom every step. We assign internal energy only when all such distances are at least 5.2 Å. Internal energy is the sum of tagged potential and kinetic energies minus center-of-mass translation. The gas gain is the change in whole-cell energy minus the change in the target's internal and translational energies.
- The reference is the energy of separated CH₃ + H or two CH₃ fragments on the **same potential**. A grid of symmetric methyl geometries gives the lowest tested mean at 1.083 Å in-plane radius and zero height. This gives an upper bound on the minimum without moving simulation atoms. Positive excess leaves a separation channel energetically open. It does not predict a lifetime. Some individual networks disagree even on the sign. No zero-point correction, radiation or nonadiabatic effect is included.
- The 50 fs contact diagnostic follows the designated C–H or C–C distance with entry at 1.2 and exit above 1.35 times the covalent-radius sum, 1.07 or 1.52 Å. Both vacuum controls passed it. The [report](bath_report.py) flags complete samples with a long contact, compact final geometry and negative mean excess for further electronic tests. A flag alone would not prove a stable product.

## A check against experiments

The [long-time model](TIMESCALES.md) uses a prescribed methyl recombination rate. It treats different gases as the same collision partner at equal number density. None of the rates below were inferred from the two trajectories or fitted to this comparison.

| He data at 298 K | Laboratory | Kinetic model | Model / laboratory |
| --- | ---: | ---: | ---: |
| 0.6 Torr | 2.15 | 5.02 | 2.33 |
| 1.0 Torr | 2.44 | 5.37 | 2.20 |
| High-pressure limit | 5.66 | 6.00 | 1.06 |

The units are 10⁻¹¹ cm³ molecule⁻¹ s⁻¹. [Cody et al.](https://www.astrochem.org/nasalaw/PDF/Cody.pdf) and [NIST](https://kinetics.nist.gov/kinetics/Detail?id=2002COD%2FPAY6060-6067%3A0) provide the low-pressure central values. At 202 K the three ratios range from 0.90 to 1.10. The limiting value uses the [Sangwan et al. high-pressure fit](https://pubmed.ncbi.nlm.nih.gov/25973698/) from 1–100 bar experiments. The ratio rises to 1.46 at 714 K. These comparisons do not measure the error in a nitrogen-rich atmosphere.

A useful next test would predict pressure-dependent rates for independent incoming states with a specified bath gas. Set aside measured temperatures and pressures before fitting anything, then compare predicted rates and uncertainties against the withheld data. An [energy-resolved master equation](https://pubmed.ncbi.nlm.nih.gov/22905697/) can model competition between cooling and redissociation over times much longer than a single encounter. It needs independently checked collision energies and rates. The ten complete samples here are insufficient to estimate them.

## Test another potential

The [five XYZ geometries](evidence/bath/primary/frozen.xyz) and [example CSV](evidence/bath/primary/ani.csv) are portable. Each frame starts with `first_size` target atoms followed by the gas partner. Evaluate the full cluster and both fragments separately, without optimizing them. Use the same model and units throughout. Enter the interaction energy in eV and the total force on the gas projected on the supplied outward unit vector in eV/Å. The [scorer](bath_score.py) requires every ID once. It compares energy to CCSD(T) and radial force to MP2. This small diagnostic set cannot validate a fitted potential by itself.

```sh
python3.12 bath_score.py --score evidence/bath/primary/ani.csv
python3.12 bath_score.py --root evidence/bath/half --score evidence/bath/half/ani.csv
```

## Reproduce

Run from the repository root. The standard requirements suffice for the archived report. The extended environment below also supports fresh calculations on Apple Silicon with Xcode command-line tools. The weight downloader verifies a pinned archive.

```sh
python3.12 -m venv build/bath-env
. build/bath-env/bin/activate
python -m pip install -r requirements-bath.txt
python verify.py
python -m unittest discover -s tests
python bath_report.py

export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
sh native/build.sh
python native/fetch_model.py build/ani-1xnr
W=build/ani-1xnr
D=runs/bath
python bath.py "$W" "$D/primary"
python bath_checks.py "$W" "$D/primary" "$D/checks.json" --double
python bath.py "$W" "$D/half" --dt 0.1 --reuse
python bath_checks.py "$W" "$D/primary" "$D/primary/direct.json" --detached
python bath_checks.py "$W" "$D/half" "$D/half/direct.json" --detached
for run in primary half
do
  R="$D/$run"
  python bath_electronic.py "$W" "$R" "$R/electronic.json"
  python bath_forces.py "$W" "$R/electronic.json" "$R/forces.json"
  python bath_score.py --root "$R" --export "$R"
done
python bath_report.py --root "$D" --output "$D/results.json"
```

Each run stores the inputs, final state, snapshot at closest gas approach per cell, stepwise extrema and [sampled history](evidence/bath/primary/summary.json) at 2 fs intervals. Coordinates and velocities use Å and Å/fs. The history stores missing values for internal energy during interaction. Distances to the gas are capped at 5.2 Å. Cell IDs −2 and −1 are the vacuum controls. Nonnegative even IDs identify CH₃ + H and odd IDs identify CH₃ + CH₃. Run directories must be new. Floating-point trajectories can diverge across devices.

[Performance checks](evidence/bath/checks.json) used an Apple M3 Pro and 11,989 atoms across 514 independent boxes. Reusing disconnected targets with byte-identical coordinates, species and order, together with buffered neighbor lists, gave a 2.31× median speedup in warm force calls on saved frames with the nitrogen cache enabled. The cache alone gave 1.01× in a separate timing. Neither optimization changed any checked output on four full batches. The original single-box code used different matrix sizes and gave small rounding differences. Against TorchANI double precision on 18 cells at four geometries, maximum batched errors were 4.65 × 10⁻⁶ eV and 1.98 × 10⁻⁵ eV/Å. These checks test implementation accuracy independently of the physical errors above.

The full 10,000-step run took 373 s. The 20,000-step repeat with reuse enabled took 858 s. These are elapsed integration timings under variable machine load, including setup. The force-call speedup did not translate into a faster full repeat. The runs cover 2 ps per cell, never a single nanosecond of continuous dynamics.
