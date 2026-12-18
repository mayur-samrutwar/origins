# Stage 3 methods and reproduction

[Results](../../FLEXIBLE.md) · [Original plan](https://github.com/mayur-samrutwar/origins/commit/30f27e95bb82af06bf8a95a82d6ee44b1e4bddda) · [Frozen predictor](https://github.com/mayur-samrutwar/origins/commit/a9a52d5f2ecdcfa75781a449de986feb079bbf55) · [First score and repeat settings](https://github.com/mayur-samrutwar/origins/commit/c8eab21ce874188ffb2bbe067b08e9d68a29b6e2)

## Electronic inputs

**Internal motion.** Frozen-core UMP2/aug-cc-pVDZ gives an isolated methyl equilibrium C–H distance of 1.087793 Å. Central differences of analytic gradients at ±0.001 Å give six vibrational modes from 495 to 3,364 cm⁻¹. The local internal energy uses symmetrized changes of C–H lengths, H–H edges and carbon height above the H plane. A quartic term in height and a stretch–height coupling use twelve additional isolated-molecule energy differences. The maximum residual on those differences was 1.17 meV. The PySCF response solver warned of residuals up to 1.44 × 10⁻⁸ against a request of 10⁻⁹. [Halving the displacement](modes_half.json) changed frequencies by at most 0.0051 cm⁻¹. This is a numerical check on the local approximation.

**Pair interactions.** A triplet ROHF guess supplies the two open-shell orbitals for singlet CASSCF(2,2). We compute each doublet fragment with CASSCF(1,1) in the full pair basis, including ghost centers, at the same deformed geometry. We add [SC-NEVPT2](https://pyscf.org/user/mrpt.html) to all three energies. The interaction is pair minus fragments with a residual 20 Å offset removed. These calculations used PySCF 2.15.0 on the CPU. The new calculations use density fitting for the orbital optimization. The distributed script explicitly selects the conventional NEVPT2 integral transform for reproducibility across memory configurations. At the six [rigid checkpoints](basis.json) the new aug-cc-pVDZ energies differ by less than 0.14 meV from the earlier conventional calculations.

**Interpolation.** We use 4,108 cc-pVDZ energies from Stage 2 to fit a base potential. We fit an additive correction using 36 old aug-cc-pVDZ examples and [384 new calculations](train.jsonl), 128 rigid and 256 deformed at a sampling temperature of 620 K. The correction depends on plane orientation, short contacts, stretching and bending. Products of exchange-invariant features multiply five exponential functions of carbon separation. A smooth switch takes the interaction to zero from 6 to 8 Å. This approximates the long-range tail. Ridge regularization was chosen on folds of electronic training data. The 20 Å reference sets an energy origin. No recombination data determined any energy, force or weight.

**Electronic validation.** For the [reserved sample](test.jsonl), radial derivatives move the entire second methyl by ±0.004 Å along the carbon axis. The original [two thresholds](protocol.md) both failed. Independently, all 24 analytic gradient components of the fitted energy agreed with central differences of a separate Python implementation to within 1.6 × 10⁻⁹ eV/Å. The latter check detects implementation errors only.

After scoring we chose one crossing and one escaping approach with closest separation between 2.90 and 3.60 Å at each temperature. We took the first qualifying index from disjoint blocks of 64 launches, starting at 0, 64, 128 and 192. CPU replays confirmed all eight outcomes. [The stored traces](traces.npz) sample positions every 1 fs up to the last recorded pre-step geometry. Electronic checks use the full 0.25 fs replays. [Sixteen geometries and 24 displacements](paths.jsonl) check the potential along paths. [Eight more calculations](triple.jsonl) use aug-cc-pVTZ at the first approaches inside 3.60 and 3.10 Å. None of these points changed the potentials.

## Trajectories and counting

The incoming center-of-mass separation is 8 Å. We draw uniform impact area, $b=8\sqrt{U}$ Å, uniform independent spatial rotations, and flux-weighted relative translation with kinetic energy distributed as Gamma(shape 2, scale $k_B T$). Velocities use Maxwell draws with molecular translation removed. The rigid controls keep the corresponding angular momenta and Stage 2 bond length of 1.089560 Å. The flexible runs integrate all eight nuclei. The radicals can stretch and bend, but the local intramolecular model cannot describe C–H dissociation. Nuclear zero-point energy, tunneling and nonadiabatic transitions are omitted.

The flexible internal coordinates sample a classical Boltzmann distribution using an independence Metropolis chain. Proposals use the harmonic Hessian. The acceptance ratio includes the internal-coordinate volume factor $(r_1r_2r_3)^2 \sin\alpha \sin\beta$. The [sampling check](controls.json) compares 48 with 192 iterations at 298 and 714 K. Scaled random draws are shared across models and temperatures within a run. Every impact parameter contributes to the denominator.

Velocity Verlet uses an analytic symmetric-top drift for the rigid controls. The Metal kernel uses single precision with fast math disabled. The CPU uses double precision. Status 2 means C–C reached 2.60 Å. Status 1 means escape to a center-of-mass distance of at least 8.05 Å with carbon separation above 7.60 Å. Status 0 means 4 ps elapsed. Status −1 guards against absolute carbon height above 0.60 Å or C–H extension or compression above 0.40 Å. No guard fired. No thermostat, background gas, artificial steering or ethane structure enters the dynamics.

For $h$ passages out of $n$ draws the reported event coefficient is

$$
k = \frac{h}{n} \pi (8\times 10^{-10}\ {\rm m})^2
\sqrt{\frac{8 k_B T}{\pi\mu}}\ \frac14\ \frac12\ 10^6.
$$

The reduced mass $\mu$ in kilograms is half the methyl mass. The factors assume an unpolarized singlet fraction of 1/4, unordered identical pairs, and conversion to cm³. The event rate per volume is $k[\mathrm{CH_3}]^2$. Radical removal through this channel would count twice the events. The [experimental fit](https://pubmed.ncbi.nlm.nih.gov/25973698/) gives $(5.66\pm0.43)\times10^{-11}(T/298\ {\rm K})^{-0.37}$ in cm³ molecule⁻¹ s⁻¹. Its inputs were known before this comparison. It measures a different observable from first passage.

We report Wilson intervals for observed passages and a separate upper count assigning every unresolved draw to passage. Paired changes and the two-temperature log slope use normal sampling intervals with the shared draws retained. The fold error is the geometric mean of the larger of prediction/reference and its reciprocal. Moving the counting boundary to 2.90 Å changed primary flexible estimates by at most 2.38%. We kept the planned boundary.

## Numerical and speed controls

- [Primary](metal) runs used 8,192 draws per cell, seed 742981, 0.25 fs steps and 2,048 trajectories per dispatch. The [half-step run](half) used identical launches. Among 98,304 matched outcomes, 50 statuses and 20 crossing decisions changed. The largest sampled flexible energy drift fell from 6.04 to 1.50 meV. We checked drift every eight steps and at termination.
- [CPU checks](cpu.npz) covered the first 256 primary draws of each cell. All 3,072 crossing decisions agreed. One escape versus timeout classification changed. Separate CPU replays of all 687 timeouts used 0.125 fs steps and a 24 ps limit. Of these, 92 reached the inner surface and one remained unresolved. These replays leave the primary estimates unchanged.
- With the interaction disabled, the Metal rigid kernel matched all 8,192 exact free-flight crossing labels. Of these, 895 crossed geometrically. No capture probability was prescribed.
- [Three timing cycles](speed.json) rotated dispatch order at each temperature, after warmup. Median wall times at 298 K for batches of 2,048, batches of 8,192, and sorted batches of 8,192 were 2.231, 0.948 and 0.661 s. At 714 K they were 2.198, 0.838 and 0.623 s. Sorting uses estimated free-flight time and restores draw order. Hashes matched in every timing trial. Timings exclude electronic calculations and launch generation.
- [The larger replication](repeat) used seed 981452, 32,768 draws per cell, 0.125 fs steps and sorted batches of 8,192. Its 393,216 trajectories took 54.9 s in the propagation calls on the M3 Pro. There were 2,679 timeouts. This checks Monte Carlo variation on the same potential.

## Reproduction

From the repository root use Python 3.12 and a fresh output folder. For the CPU kernel use Clang with C++17 support. Metal additionally requires macOS and the Apple development tools.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
mkdir -p runs/flex
sh native/build_flex.sh
python -m unittest discover -s tests -p 'test_flex.py' -v
python flex_fit.py runs/flex/potential.json
python flex_check.py runs/flex/checks.json
python flex_check.py runs/flex/basis.json --basis
python flex_compare.py runs/flex/score
python flex_compare.py runs/flex/replication.json --replicate
```

The scoring scripts verify exact input hashes. Changes in library versions, hardware or linear algebra routines may change the final bits. The tests also recalculate the archived counts directly. To run new trajectories using the frozen model, use the commands below. For a small CPU example use `python flex_dynamics.py runs/demo --backend cpu --n 128 --temperatures 298 --modes large_flex`.

```sh
python flex_dynamics.py runs/flex/metal
python flex_dynamics.py runs/flex/half --dt .125
python flex_replay.py runs/flex/cpu.npz --folder runs/flex
python flex_compare.py runs/flex/rescore --folder runs/flex
python flex_dynamics.py runs/flex/repeat --n 32768 --seed 981452 --dt .125 --ordered --batch 8192
python flex_compare.py runs/flex/new-repeat.json --replicate --folder runs/flex
python flex_controls.py runs/flex/controls.json --metal
python flex_speed.py runs/flex/speed.json
```

To regenerate the electronic evidence, install `requirements-quantum.txt`. These commands write a separate copy. The fitting and trajectory scripts use the archived inputs under `evidence/flexible`. To propagate newly calculated inputs, substitute them in a separate checkout, refit and identify the new model separately. Redraw the figure using Matplotlib 3.11.2 and `python flex_plot.py runs/flex/benchmark.png`.

```sh
python -m pip install -r requirements-quantum.txt
python flex_structure.py runs/flex/methyl.json
python flex_controls.py runs/flex/modes_half.json --modes
for part in train test reference
do
  python flex_electronic.py runs/flex/raw "$part" --workers 2
  python flex_electronic.py runs/flex/raw "$part" --pack "runs/flex/$part.jsonl"
done
python flex_paths.py runs/flex/path-raw runs/flex
python flex_triple.py runs/flex/triple-raw runs/flex
```
