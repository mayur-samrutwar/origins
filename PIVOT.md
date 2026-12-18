# Methyl capture from trajectories and VRC-TST

**Neither calculation reproduced the laboratory curve.** Direct trajectories were 19–30% low. One-way variable reaction coordinate transition state theory (VRC-TST) was 18–28% high. A follow-up that accounts for motion in both directions brought the estimates closer together. Both then fell below the laboratory fit.

[Protocol](https://github.com/mayur-samrutwar/origins/commit/aaa1f0a598ef4f19e1795e2b53748d19fb88385b) · [Frozen model](https://github.com/mayur-samrutwar/origins/commit/0c390cf037a2f8c2982b15bf68176abde0869cfe) · [Methods and reproduction](evidence/pivot/methods.md) · [Rates CSV](evidence/pivot/rates.csv) · [Full results](evidence/pivot/results.json)

![Predicted methyl capture rates and the high-pressure experimental fit](evidence/pivot/benchmark.png)

## Primary predictions

All rates are event coefficients in **10⁻¹¹ cm³ molecule⁻¹ s⁻¹**. Parentheses give 95% sampling intervals. The [Sangwan et al. high-pressure recombination fit](https://pubmed.ncbi.nlm.nih.gov/25973698/) was known in advance. Its four values come from one fitted curve. They did not enter the model or the choice of dividing surface.

| K | Stage 4 rerun | Pair update only | Both updates, direct | Both updates, VRC-TST | Laboratory fit |
|---:|---:|---:|---:|---:|---:|
| 292 | 3.41 | 4.01 | 3.99 (3.82–4.16) | 6.84 (6.77–6.92) | 5.70 |
| 298 | 3.36 | 4.00 | 3.98 (3.81–4.15) | 6.69 (6.61–6.77) | 5.66 |
| 500 | 3.04 | 3.53 | 3.53 (3.35–3.72) | 5.69 (5.61–5.77) | 4.67 |
| 714 | 2.88 | 3.31 | 3.33 (3.14–3.54) | 5.25 (5.18–5.33) | 4.10 |

The Apple M3 Pro ran 196,608 primary trajectories. A direct hit means first inward C–C passage to 2.60 Å within 4 ps. Each case used 16,384 launches from 10 Å. The Stage 4 control shares that new launch protocol. The combined update raised direct rates by 16–18%. Most of the change came from the intermolecular potential. The paired sampling interval for the extra effect of vibration included zero at each temperature.

The [variational calculation](evidence/pivot/vrc.json) used the same potential, separate thermal draws and no trajectory outcomes. The GPU evaluated 19,136,202 pair energies across 1,962 candidate surfaces. Double precision selected the same optima at all four temperatures. Each optimum was evaluated on 32,768 independent draws. VRC-TST estimates equilibrium inward flux. A molecule crossing that surface can turn back.

The geometric mean fold errors were 1.58 for the control, 1.35 for the combined trajectories and 1.22 for VRC-TST. The corresponding endpoint exponents were −0.192, −0.200 and −0.296, compared with −0.37 experimentally. Neither primary method landed within the planned prefactor range at any temperature.

## Where the difference comes from

At 298 K, [2,237 paths entered the selected surface](evidence/pivot/crossings.json). Of those, 1,811 reached 2.60 Å, 411 escaped and 15 remained unresolved at 4 ps. Some crossed the surface repeatedly.

After scoring, we launched 84,810 additional trajectories from exposed facets with paired forward and reversed velocities. We measured the difference in flux reaching the inner boundary. No empirical multiplier was applied. The [4 ps diagnostic](evidence/pivot/flux.json) and [24 ps follow-up](evidence/pivot/follow.json) are separate from the primary predictions.

| K | Direct with follow-up | Net surface flux with follow-up | Net / one-way on fresh draws |
|---:|---:|---:|---:|
| 292 | 4.07 | 4.28 | 62% |
| 298 | 4.05 | 4.22 | 62% |
| 500 | 3.55 | 3.76 | 66% |
| 714 | 3.34 | 3.49 | 66% |

The two estimates differ by 4–6% after follow-up. Their sampling intervals overlap at each temperature. One combined direct trajectory and one surface launch remained unresolved at 24 ps. These results support a substantial effect of recrossing and return motion within this model. They leave a common shortfall against experiment.

## What improved

The pair model adds a triple-zeta basis correction, an orientation-dependent quadrupole interaction and dispersion computed from molecular response. The internal model adds anharmonic terms trained on 192 new quantum energy and force calculations. All five [predeclared electronic checks](evidence/pivot/checks.json) passed.

| Held-out RMS error | Stage 4 | Stage 5 |
|---|---:|---:|
| 16 pair energies, meV | 8.97 | 3.71 |
| 8 pair energies at 4.6–7.25 Å, meV | 0.647 | 0.593 |
| 4 radial forces, eV/Å | 0.0153 | 0.00597 |
| 64 isolated methyl geometries, Cartesian forces, eV/Å | 0.268 | 0.0154 |

The long-range gain is modest. One weak interaction at 6.1 Å had the wrong sign. The largest pair energy error was 11.3 meV at 3.25 Å. More angular and force checks near the variational surfaces would test whether the remaining rate bias comes from the electronic model.

All 3,072 double-precision CPU replay classifications matched the GPU. Halving the step changed four of 8,192 classifications. No primary trajectory triggered a deformation guard. The model treats vibration classically, assumes a 1/4 singlet fraction and omits bath collisions. **It cannot establish stable ethane formation.**
