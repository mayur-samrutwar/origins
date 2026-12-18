# Stage 4 methods and reproduction

[Study plan](protocol.md) · [Frozen models](https://github.com/mayur-samrutwar/origins/commit/241300299d55363f4132e4a4184bdccc00513465) · [Geometry selection](../../force_samples.py) · [Training](../../force_fit.py) · [Validation](../../force_validate.py) · [Scattering](../../force_run.py) · [Scoring](../../force_score.py)

## What was independent

The [protocol and coordinates](https://github.com/mayur-samrutwar/origins/commit/861dade3d81cc2f0d4adce2998035b1b6eec8759) were published before training and testing the new models. We knew the kinetic reference and Stage 3 errors. We did not tune a rate coefficient, the singlet fraction, the launch distribution, the crossing radius or a product yield. The independent quantities here are the new quantum targets and the incoming draws used for the rate experiment. All models share the same electronic method and sampling assumptions.

From the [two Metal sampling pools](pool) we took one frame per encounter. The 96 [training](train_geometry.jsonl) and 48 [validation](test_geometry.jsonl) geometries use different random seeds. The frame index is a step of 0.125 fs on the double-precision CPU replay. The strata select close passes and escapes for electronic sampling only. A new rate run includes every launch. The geometry pools sample the Stage 3 surface, so validation can miss regions a different surface would preferentially visit.

## Which forces were computed

We computed separate electronic energies for each center and four displaced geometries. Each energy uses a singlet CASSCF(2,2) pair and both CASSCF(1,1) doublet fragments in the full dimer basis. The two fragment calculations include ghost centers. The orbitals use density fitting. Conventional [strongly contracted NEVPT2](https://pyscf.org/user/mrpt.html) supplies the correlation energy. The basis is aug-cc-pVDZ throughout. We reuse the [Stage 3](../flexible/methods.md) far offset and isolated methyl potential. Pair minus both fragments isolates interaction energy at the actual deformed geometry.

For direction $u$ and nuclear coordinates $x$, the interaction force projection is

$$
F_u(x)=\frac{V(x-hu)-V(x+hu)}{2h},\qquad h=0.004\ {\rm Å}.
$$

A positive radial projection points outward. In the first displacement all four atoms of fragment B move along the carbon axis. The second direction cycles through four distinct motions. Tilt moves the three H atoms tangentially about an in-plane axis through carbon, with unit total displacement norm. Umbrella moves the three H atoms along their common plane normal. Lateral translates B perpendicular to the carbon axis. Stretch moves one H along its C–H bond. The displacement vectors are in the geometry files. These generalized forces have units eV/Å. We compute two projections per geometry without reconstructing a full quantum force vector. The simulator evaluates all 24 Cartesian components from its fitted scalar energy.

The [training](train.jsonl) and [test](test.jsonl) archives retain the pair and fragment energies, occupations, spin checks and coordinates. The [half-displacement check](fine.jsonl) uses 24 training frames and 96 additional displaced calculations. A disk-space error interrupted the initial CPU batch. We resumed from completed points using shared exact Coulomb integrals stored with eightfold symmetry within a geometry and in-memory HDF5 orbital intermediates. The input basis and convergence criteria stayed fixed. The storage field identifies these records. The [storage comparison](storage.json) repeats two original five-point calculations with this implementation.

## Model selection

All three potentials use the same invariant features, 600 coefficients, 6–8 Å switch and native energy gradient as Stage 3. For a new model we fit a ridge-regularized change to the frozen Stage 3 coefficients. We keep the 420 old augmented-basis training energies as constraints with half weight on residuals. The energy control adds the 96 new center energies. The primary model includes both force projections at each of those centers. No prior validation labels enter either fit.

For electronic energy E expressed in eV, divide the energy residual by $0.005+0.03|E|$ and the force residuals by $0.05+0.08|E|$. This limits the leverage of highly repulsive geometries. The candidate grid compares two radial penalties, two angular feature scalings and eight ridge strengths from 0.01 to 100,000. The force model additionally tests four multipliers from 0.5 to 4 on force residuals. Both models minimize their respective mean squared standardized errors, leaving out one training temperature at a time. The energy control uses only energy errors. [All settings and coefficients](models.json) are retained. The native interaction gradient is compared to separate central energy differences. Only the 48 previously unused cases determine the new electronic decision.

## From trajectories to rates

The M3 Pro GPU propagates thermally vibrating, rotating methyl radicals using the fitted energy surface. PySCF quantum calculations use the CPU. The six internal modes per radical are classical. The model omits nuclear zero-point effects, electronic transitions, alternative products, gas collisions and chemistry beyond the first inward crossing. It samples a known pair of radicals, with no thermostat or imposed bond.

The [Stage 3 sampling and event convention](../flexible/methods.md) is retained. Multiply the observed passage fraction by the area of the 8 Å incident disk, the mean relative Maxwell speed, 1/4 for unpolarized singlets and 1/2 for unordered identical pairs. Convert to cm³ molecule⁻¹ s⁻¹. Weights are applied to every launch. The rate code uses the first passage within 4 ps to 2.60 Å as a proxy. [Sangwan et al.](https://pubmed.ncbi.nlm.nih.gov/25973698/) inferred a high-pressure recombination coefficient from methyl decay. The four reference values sample one fitted curve. The range based on the reported prefactor uncertainty is descriptive.

Each cell uses 32,768 launches, seed 4072591, and a 0.125 fs step. The models share incident draws. The thermal scaling reuses the random stream across temperatures. The GPU uses sorted batches, restores draw order and disables fast math. Status 2 denotes a crossing, 1 escape, 0 timeout and −1 excessive deformation. The denominator always includes unresolved draws. The results report a separate upper count assuming all of them eventually cross. We replay timeouts up to 24 ps on the CPU at the same step, preserving the original 4 ps result. The CPU also replays the first 256 draws in each cell in double precision. The first 2,048 per temperature for the force-trained surface are repeated on Metal at 0.0625 fs.

The [rate table](rates.csv) includes the planned 2.75 and 2.90 Å sensitivity tests. Additional counts at 3.12, 3.65, 4 and 5 Å diagnose where trajectories turn back. These counts are nested. An outer crossing is necessary to reach a smaller radius. Wilson intervals cover finite sampling only. The [full scores](results.json) include paired changes and the endpoint log slope with matched-draw sampling intervals. The geometric mean fold error averages absolute log ratios before exponentiation.

## Numerical checks

- The [smaller displacement](displacement.json) changed radial projections by 4.66 × 10⁻⁶ eV/Å RMS and the other projections by 1.10 × 10⁻⁵ eV/Å. This checks finite differencing within one electronic method. The two repeated five-point calculations agreed with the original interaction energies to within 2 × 10⁻¹³ eV.
- The 393,216 primary trajectories used 2.817 billion integration steps and 47.0 seconds of measured Metal kernel time. This excludes launch generation, compilation, CPU controls and electronic calculations. No deformation guard fired. Across all three models 2,861 trajectories timed out. The longer CPU replays added 420 crossings and left three unresolved. The four primary force-trained estimates after following timeouts were 3.63, 3.60, 3.22 and 3.02 in units of 10⁻¹¹ cm³ molecule⁻¹ s⁻¹.
- One of 3,072 CPU replays changed a crossing label. Half steps changed two crossing labels in 8,192 matched paths. All three differences involved a timeout. The maximum sampled energy deviation in the matched half-step experiment fell from 1.05 to 0.32 meV.
- The [additional diagnostics](diagnostics.json) compare eight earlier path energies with two basis sets. RMS errors relative to the earlier aug-cc-pVTZ calculations were 27.3 meV for Stage 3, 11.2 meV after adding energies and 10.7 meV after adding forces. These eight previously known cases are an exploratory comparison.

## Isolated radical check after scoring

The internal vibration potential was unchanged. The Stage 3 umbrella scan extended to an absolute carbon height of 0.26 Å above the plane of the hydrogen atoms. At 298 K, 1,845 of 5,068 crossings exceeded that height at some point. At 714 K the corresponding count was 1,862 of 2,768. We checked the [internal forces](internal.json) separately after scoring. From the first 256 CPU replays at each temperature, we used the first four crossings and first four returns approaching within 3.65 Å. For each trajectory we took the radical with the greatest absolute pre-step height and evaluated it at launch and at that peak. The selection emphasizes strong bending.

We compared the isolated local energy and all 12 Cartesian force components with frozen-core UMP2/aug-cc-pVDZ gradients. RMS energy errors were 12.3 and 12.7 meV, and Cartesian force errors were 0.153 and 0.169 eV/Å at launch and peak respectively. These internal forces differ from the interaction projections in the primary tests. PySCF reported response residuals up to 3.89 × 10⁻⁸ against 10⁻⁹ requested. For the largest absolute component discrepancy per temperature and sample type, [central energy differences](internal_fd.json) at ±0.0001 Å agreed with the analytic force within 7.1 × 10⁻⁷ eV/Å. We left the trajectory potential fixed. This small check cannot establish how the internal model biases the rate.

## Reproduction

Use Python 3.12 from the repository root, Clang with C++17, and a fresh output directory. The following commands rebuild the fit and scores from the archived electronic and trajectory data. The tests also cover the earlier reserved cases.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
sh native/build_flex.sh
mkdir -p runs/forces
python force_fit.py runs/forces/models.json
python force_validate.py runs/forces/checks.json
python force_validate.py runs/forces/displacement.json --fine
python force_score.py runs/forces
python force_transfer.py runs/forces/diagnostics.json
python -m unittest discover -s tests -p 'test_force_capture.py' -v
```

For new trajectories use macOS with Metal. Running again checks completed groups and resumes. The CPU controls follow the primary run. Keep library versions fixed since bit-level input hashes are checked.

```sh
python force_run.py runs/forces --kinds main half
python force_run.py runs/forces --kinds cpu long --workers 2
python force_score.py runs/forces/new --folder runs/forces
```

For new electronic calculations install `requirements-quantum.txt`. Exact electronic points are resumable. Reduce the worker count for machines with limited memory. The scripts read frozen evidence by default so a rerun does not silently change the published model. To propagate changed inputs, use a separate checkout and replace the corresponding input artifacts there, starting with the geometry set. To redraw the figure, install Matplotlib 3.11.2 and run `python force_plot.py runs/forces/benchmark.png`.

```sh
python -m pip install -r requirements-quantum.txt
python force_samples.py runs/forces --pool
python force_samples.py runs/forces --source runs/forces
for part in train test fine
do
  python force_quantum.py runs/forces/raw "$part" --workers 3
  python force_quantum.py runs/forces/raw "$part" --pack "runs/forces/$part.jsonl"
done
python force_validate.py runs/forces/storage.json --storage
python force_internal.py runs/forces/internal.json
python force_internal.py runs/forces/internal_fd.json --verify --folder runs/forces
```
