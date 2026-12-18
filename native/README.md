# Gas parcels on Apple Silicon

[Inspect the saved coordinates](https://mrsr.in/projects/origins/gas) · [Energy and force checks](results/parity.json) · [Water chemistry](results/water.json)

All atoms move together in one periodic cube. The native GPU evaluates a learned potential. The webpage reads two saved frames. This is a short gas-phase simulation of a possible environment. It does not establish a pathway to life or reproduce the complete Miller–Urey apparatus.

The [near-surface run](../ATMOSPHERE.md#local-gpu-checks) uses a separate atmospheric input and follows 95,000 atoms. [Inspect its two frames](https://mrsr.in/projects/origins/surface).

[Long trajectories and restarts](../TIMESCALES.md) use the same eight networks with tiled evaluation and optional reuse of exact nitrogen-pair energies and gradients.

[Gas cooling](../BATH.md) adds independent periodic boxes. In this mode the solver tracks the closest approach to a tagged group and can reuse unchanged copies until the gas comes within range.

[Molecular encounters](../ENCOUNTERS.md) add independent nonperiodic groups, Metal Coulomb and exchange calculations, spin-resolved trajectories and a replay of the eight close pairs in the near-surface gas. The periodic gas still uses the original neighbour search.

## Measurements

The table counts distinct pairs of starting particles with at least one interatomic distance below 2.5 Å. A particle may be a molecule, radical or single atom. Repeated encounters of the same pair count once.

| Scenario | Atoms | Starting gas K / bar | Duration, fs | Close pairs | New contacts lasting ≥50 fs |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Ambient](results/cool/summary.json) | 2,167 | 293 / 1.00 | 1,000 | 2 | 0 |
| [Impulse](results/shock/summary.json) | 2,167 | 3,020 / 73.15 | 1,000 | 23 | 0 |
| [Same impulse, half step](results/fine/summary.json) | 2,167 | 3,020 / 73.15 | 1,000 | 23 | 0 |
| [Cooling after impulse](results/wide/summary.json) | 69,335 | 2,768 / 48.36 | 100 | 33 | 0 |
| [Finite pulse with UV](results/uvparcel/summary.json) | 8,668 | 2,511 / 49.14 | 200 | 12 | 0 |
| [Hydrogen-rich pulse, arrival](results/wetjump/summary.json) | 8,310 | 2,620 / 57.36 | 200 | 25 | 0 |
| [Hydrogen-rich, cold internal velocities](results/rich/summary.json) | 91,383 | 2,472 / 44.52 | 100 | 116 | 0 |
| [Hydrogen-rich, hot internal modes](results/hot/summary.json) | 91,383 | 2,472 / 44.52 | 100 | 185 | 0 |

These windows are short and some use the same initial states. Do not pool the counts as independent trials. Every step was checked. The geometric screen cannot establish electronic bond order. A negative screen only describes the sampled states and times.

The [large gas volume](results/rich/summary.json) has a 70.16 nm side. It starts with 37,181 N₂, 6,626 H₂, 735 H₂O, 433 CO₂, 41 CH₄, 26 H, 10 CO, 3 CH₃ and 1 OH. These constituents came from the continuum calculation. None of them count as an atomistic discovery. The browser shows a depth slice and a magnified projection. Coordinates in [view.json](results/rich/view.json) are quantized for display only, with error under 0.006 Å per component. The simulation uses the unrounded positions.

## Earth assumptions

The [geological context](https://journals.sagepub.com/doi/full/10.1089/ast.2021.0139) and [Archean atmosphere review](https://pubmed.ncbi.nlm.nih.gov/32133393/) support examining an oxygen-poor atmosphere, liquid water and diverse mineral chemistry. No unique gas composition, pressure, water chemistry or starting date for life is known. The [baseline](../SOURCES.md) is a modeled 3.9-billion-year-old atmosphere at 292.95 K and 1 bar. It contains 10% CO₂, 1.61% water vapor, 1.65 ppm CH₄, trace O₂ and the balance N₂. The [scale calculation](results/scale.json) gives 5.23 × 10¹⁹ atoms per cm³ at the surface and approximately 2.25 × 10⁴⁴ atmospheric atoms on an Earth-sized planet. It uses ideal gas density and a uniform column mass of pressure divided by surface gravity.

* **Lightning.** The archived impulse and finite 2 μs heating cases use 1,000 J/m and a 5.5 mm radius. [inputs.py](inputs.py) computes separate shock states for each gas using the parent [neutral gas solver](../origins/shock.py). Times are measured from local shock arrival. The finite pulse snapshots use the nearest integration output to 0.3 μs. The high temperatures and pressures are local transient conditions.
* **UV.** A surface radiation calculation supplies photolysis to the continuum model before sampling. In the [paired light and dark calculations](results/scale.json) the largest absolute mole-fraction difference at 0.302 μs was 4.18 × 10⁻¹⁵, too small to interpret as a resolved physical effect. Both cases give identical integer inventories at 4,096 and 45,056 particles. No photon or spark is injected into a trajectory.
* **Hydrogen sensitivity.** The dry mix uses 15% H₂, 1% CO₂, 0.1% CH₄ and the balance N₂ from the [DeWitt experiments](https://cires1.colorado.edu/jimenez/Papers/2009_AstroBio_DeWitt_Pub.pdf) and the [composition clarification](https://pmc.ncbi.nlm.nih.gov/articles/PMC3796891/). We assigned 1.61% water vapor by diluting that dry mix and computed a fresh pulse without sunlight. This tests a hydrogen-rich alternative. It is not a reconstruction of the laboratory apparatus.
* **Water.** [water.py](water.py) uses PHREEQC 3.8.6 with the same ambient temperature and CO₂ partial pressure. The 18 equilibrium cases vary the [USGS seawater cations](https://water.usgs.gov/water-resources/software/PHREEQC/documentation/phreeqc3-html/phreeqc3-63.htm) by factors of 0.05, 0.25 and 1. Chloride balances all but 0.5, 2 or 10 milliequivalents of cation charge per kg water. We assumed 100 μmol/kg Fe(II), 0.1 μmol/kg sulfide, 1 or 10 μmol/kg total phosphate, pe = −4 and amorphous silica saturation. Solving for pH gave 5.20–6.71. These illustrative choices explore [uncertain prebiotic water chemistry](https://pmc.ncbi.nlm.nih.gov/articles/PMC9440033/). Ionic activity corrections are less reliable at high salinity. Mineral saturation indices do not model precipitation kinetics. Water and gas share boundary conditions only. Ions and mineral surfaces do not interact with the GPU atoms.

## Numerical method and limitations

The [ANI-1xnr ensemble](https://www.nature.com/articles/s41557-023-01427-3) was designed for condensed-phase chemistry. Extrapolating to hot, dilute gas requires independent checks. Its neutral short-range description covers H, C, N and O. There are no explicit electrons, charged plasma, spin dynamics, excited states or long-range electrostatics. A whole-box first-principles calculation would require a different method.

1. The number density follows the ideal gas law. Largest-remainder apportionment converts the input mole fractions to counts. For example, 45,056 baseline particles correspond to just 0.074 expected CH₄. There is no forced minimum abundance. Random uniform centers and orientations exclude starting intermolecular overlaps below 2.7 Å. No trajectory steers atoms together.
2. Centers of mass have Maxwell-distributed velocities with total momentum removed. The first four runs and the large cold-internal comparison use fixed initial templates and 292.95 K internal velocities. This simplifying assumption can synchronize vibrations. With `--thermal`, the initial geometries sample classical harmonic modes around local model minima. Internal modes start at ambient for a sudden jump and at the local gas temperature for later snapshots. There is no subsequent thermostat or geometry constraint.
3. The 2,472 K harmonic initialization of the largest box failed a preflight test with both seeds 417 and 418. Each gave two H₂ distances below 0.48 Å. The [failed samples remain recorded](results/scale.json). The `--h2-fci` option uses a [two-electron singlet full configuration interaction curve](inputs/h2.json) in a finite cc-pVTZ basis for isolated H₂. It maps the same quantiles to a classical radial density proportional to r² exp(−V/kT) between 0.18 and 2.50 Å. Changing the upper bound to 1.80 Å shifted the checked quantiles by at most 0.000046 Å. Nuclear quantum effects are absent. [Force comparison](results/h2_check.json) covers the initial distribution. All subsequent dynamics use the same ANI forces.
4. The CPU constructs periodic neighbor lists with a 1.6 Å buffer. A displacement of 0.8 Å triggers a rebuild. The GPU computes 5.2 Å radial and 3.5 Å angular descriptors and derivatives, then forward and reverse matrix operations in float32 with fast math disabled in the custom kernels. Force accumulation and velocity Verlet use float64. All eight models contribute equally. Isolated homonuclear pairs share one equivalent network evaluation only while neither has another neighbor inside 5.2 Å. Both atoms retain their degrees of freedom.
5. A new pair enters the event log within 1.20 times the sum of [covalent radii](https://doi.org/10.1039/B801115J) and exits beyond 1.35 times that sum. Starting bonds are monitored separately for stretches. Hysteresis avoids counting threshold oscillations as distinct formations. The [isolated compression scan](results/compression.json) exposes unphysical inner minima in N₂ and O₂. The integrator aborts below 0.86 Å for N–N and 0.89 Å for O–O. Other conservative floors are in [run.py](run.py). These checks cannot detect every invalid extrapolation.

## Verification

* The [double-precision CPU check](results/parity.json) compared every model on 25 geometries including periodic boundaries. Maximum energy and force deviations were 1.75 × 10⁻⁶ eV and 1.73 × 10⁻⁵ eV/Å or smaller.
* The [M3 Pro benchmark](results/benchmark.json) measured 1.44–1.58× faster force evaluations for 2,167 to 69,335 atoms. Symmetry on and off gave identical energies, forces and contact lists on these frames. The benchmark excludes time integration and disk writes. At the impulse, halving the timestep from 0.2 to 0.1 fs reduced peak energy drift per atom from 1.13 × 10⁻⁵ to 2.83 × 10⁻⁶ eV.
* The [independent dimer audit](results/electronic.json) extracted the closest intermolecular pair in each series of saved 10 fs frames. Counterpoise-corrected MP2/cc-pVDZ gave repulsions of 0.063 eV for H₂O–CO₂ and 0.918 eV for N₂–N₂. The ensemble gave 0.011 and 0.877 eV. Errors exceeded the ensemble spread in both examples. MP2 is itself an approximate reference. Two comparisons do not validate reaction barriers or rates.
* The hot run's maximum per-atom RMS spread across the eight force vectors was 1.85 eV/Å. Treat this scenario as exploratory. All 56,430 threshold events involved stretches of existing bonds. Of the 122 H₂ pairs flagged for at least 50 fs, 50 were already stretched at the first frame. At the endpoint all 122 were below the separated-atom energy by at least 2.59 eV when evaluated as isolated dimers with the FCI curve and their relative kinetic energy. Eight had another atom within the model cutoff. [This diagnostic](results/hot/endpoint.json) gives no convincing evidence of dissociation. It omits the surrounding gas and cannot determine a reaction history.

## Reproduce

Use the repository root, Python 3.12, Apple Silicon with Metal access and Xcode command-line tools. The [authors’ weights](https://github.com/atomistic-ml/ani-1xnr/tree/7f6fedde9e8c03288ea3a7ee6f57f044f6e365c5) are downloaded separately. The fetcher verifies the archive hash and extracts an allowlist of model files. No weights are included here.

```sh
python3.12 -m venv build/native-env
. build/native-env/bin/activate
python -m pip install -r native/requirements.txt
python native/fetch_model.py build/ani-1xnr
sh native/build.sh
python native/validate.py build/ani-1xnr --output build/parity.json
python native/run.py build/ani-1xnr runs/example --scenario impulse --molecules 1024 --steps 5000 --dt .1
```

Run `sh native/reproduce.sh` for the benchmarks and eight cases. The largest uses several GB of unified memory. Runs are finite, write to fresh directories and stop on the short-distance guard. Each writes a summary, a sampled CSV, initial state and final state. Use `--save` for additional 10 fs frames. Times depend on hardware, compilation and file output. The first campaign saved extra stretch snapshots and used the uncompressed solver for the first four cold-template trajectories. The current code limits snapshots while preserving the event checks. The [hot event log](results/hot/events.json.gz) is losslessly compressed for distribution by `native/archive.py`.

The included input tables suffice for the runs. To regenerate references, run the following in the indicated environment. Do this in a disposable copy because the first commands overwrite derived input files.

```sh
# Parent requirements.txt environment, with the parent atmosphere data
python native/inputs.py

# PySCF 2.15.0, SciPy 1.18.1 and NumPy 2.5.5
python native/hydrogen.py native/inputs/h2.json
python native/electronic_check.py extract build/dimers.json runs/parcels/cool runs/parcels/shock
python native/endpoint.py runs/parcels/hot build/endpoint.json

# Native environment
python native/modes.py build/ani-1xnr build/recomputed
python native/h2_check.py build/ani-1xnr build/h2_check.json
python native/electronic_check.py compare build/dimers.json build/ani-1xnr build/electronic.json
python native/snapshot.py runs/parcels/rich build/view.json
```

The portable tests run with the parent Python requirements using `python -m unittest discover -s tests`. The release stores input fractions, seeds, solver settings, per-run summaries, traces and model fingerprints. A trajectory hash identifies an exact execution. Floating-point changes across devices and software versions can alter trajectories.
