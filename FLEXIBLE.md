# Can flexible methyl radicals predict capture?

**The rates fall with temperature, but all four estimates are 37–46% below the experimental fit.** The interaction model also failed both accuracy checks fixed before scoring. These are provisional predictions of close encounters. They do not establish a stable ethane molecule.

[Protocol](evidence/flexible/protocol.md) · [Frozen model](https://github.com/mayur-samrutwar/origins/commit/a9a52d5f2ecdcfa75781a449de986feb079bbf55) · [Rates CSV](evidence/flexible/rates.csv) · [All scores](evidence/flexible/results.json) · [Larger repeat](evidence/flexible/replication.json) · [Methods and reproduction](evidence/flexible/methods.md)

![Rates and bending during two collisions](evidence/flexible/benchmark.png)

## What we measured

We launched two methyl radicals with random orientations and thermal velocities on an Apple M3 Pro GPU. Each trajectory ended at its first inward carbon separation of 2.60 Å, escape or a 4 ps time limit. We specified the reactants and singlet entrance channel. We applied no steering force, cooling or product constraint.

Event coefficients are in **10⁻¹¹ cm³ molecule⁻¹ s⁻¹**. Each of the first three models used the same 8,192 incident draws per temperature. The separate repeat used 32,768 new draws per temperature and model, with half the time step. Only its flexible results appear here.

| K | Rigid cc-pVDZ | Rigid aug-cc-pVDZ | Flexible aug-cc-pVDZ (95% sampling interval) | Flexible repeat | High-pressure fit |
|---:|---:|---:|---:|---:|---:|
| 292 | 1.54 | 3.08 | 3.09 (2.93–3.27) | 3.22 | 5.70 |
| 298 | 1.55 | 3.08 | 3.09 (2.92–3.26) | 3.21 | 5.66 |
| 500 | 1.57 | 2.65 | 2.85 (2.67–3.05) | 2.83 | 4.67 |
| 714 | 1.54 | 2.48 | 2.57 (2.38–2.77) | 2.63 | 4.10 |

The four reference values sample one [Sangwan et al. high-pressure recombination fit](https://pubmed.ncbi.nlm.nih.gov/25973698/). We knew the fit from [earlier stages](CAPTURE.md) and used it only for scoring. The experiment inferred recombination from methyl decay. Our first-passage rate is a proxy. The calculation omits gas stabilization, return after crossing, other electronic surfaces and quantum nuclear motion. The intervals describe sampling uncertainty alone.

**The larger basis mattered more than flexibility.** At 298 K, switching rigid potentials raised the count from 551 to 1,095. Adding vibrations gained 315 crossings and lost 312 on matched draws. The net change of three was within sampling uncertainty. The larger repeat showed a small increase with flexibility at the two higher temperatures. The basis comparison includes the effect of fitting two different potentials.

**The trend is too shallow.** The flexible model's endpoint temperature exponent was −0.208 against −0.37 from experiment. Its geometric mean fold error was 1.72×. The larger repeat gave −0.228 and 1.68×. Even if all 105 unfinished flexible trajectories at 298 K crossed, the primary estimate would rise only to 3.38. Longer replays gave 3.14.

## Where the model fails

| Independent electronic check | Required RMS error | Observed |
|---|---:|---:|
| 45 reserved interactions with magnitude below 0.2 eV | <5 meV | **10.6 meV** |
| 10 reserved radial derivatives | <0.05 eV/Å | **0.121 eV/Å** |

Across [all 64 reserved energies](evidence/flexible/checks.json) the RMS error was 26.7 meV. We left the model unchanged. New [quantum calculations along eight paths](evidence/flexible/paths.json) showed where interpolation can fail. On four incoming crossings, the energy error rose from 9.5 meV RMS near 3.60 Å to 27.3 meV at 3.10 Å and 94.4 meV just before the stop. These few paths illustrate the risk. They cannot determine the error in the rate.

The [aug-cc-pVTZ checks](evidence/flexible/triple.json) lowered the calculated energy at all eight sampled approach geometries by 3.5–22.4 meV relative to aug-cc-pVDZ. Triple-zeta was a diagnostic. The GPU used analytical forces from potentials fitted to electronic energies computed on the CPU.

## What to improve next

Train on deformed geometries along fresh approaches and returns, include force information, then check an untouched set of energies and forces before using the rates for atmospheric chemistry. The [GPU timing tests](evidence/flexible/speed.json) cut median dispatch time at 298 K from 2.23 s to 0.66 s for 8,192 flexible collisions with identical recorded values. Increasing the trajectory count alone leaves the electronic errors in place.
