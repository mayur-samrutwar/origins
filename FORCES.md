# Do quantum forces improve methyl capture predictions?

**The updated model passed the three planned electronic checks on fresh collision geometries. Its predicted capture rates were still 26–37% below the experimental fit.** Fresh geometries explained almost all of the rate gain. Adding force measurements improved the accuracy of the forces themselves.

[Protocol](evidence/forces/protocol.md) · [Frozen models](https://github.com/mayur-samrutwar/origins/commit/241300299d55363f4132e4a4184bdccc00513465) · [Methods and reproduction](evidence/forces/methods.md) · [Rates CSV](evidence/forces/rates.csv) · [Full scores](evidence/forces/results.json)

![Predicted rates and electronic errors](evidence/forces/benchmark.png)

## Controlled rate comparison

We ran 393,216 trajectories on an Apple M3 Pro, with the same 32,768 launches for each model at each temperature. The first model reruns the Stage 3 potential on the new draws. The second uses 96 fresh center energies. The third adds 192 quantum force projections on those centers. The latter two use the same functional form, old training constraints and selected ridge strength.

Event coefficients are in **10⁻¹¹ cm³ molecule⁻¹ s⁻¹**. Parentheses give 95% sampling intervals for the primary prediction.

| K | Stage 3 rerun | Fresh energies | Energies and forces | Laboratory fit |
|---:|---:|---:|---:|---:|
| 292 | 3.29 | 3.60 | 3.59 (3.50–3.68) | 5.70 |
| 298 | 3.28 | 3.58 | 3.56 (3.47–3.65) | 5.66 |
| 500 | 2.94 | 3.22 | 3.22 (3.12–3.32) | 4.67 |
| 714 | 2.77 | 3.00 | 3.01 (2.91–3.12) | 4.10 |

The force-trained model raised rates by 8–10% relative to the Stage 3 rerun. Its difference from the energy-only update was at most 0.51% across temperatures. The geometric mean fold error fell from 1.63× to 1.49×. The endpoint temperature exponent remained too shallow at −0.198 compared with −0.37. None of the four estimates fell in the planned reference range.

We knew the [Sangwan et al. high-pressure fit](https://pubmed.ncbi.nlm.nih.gov/25973698/) in advance. No rate data entered the models. The four reference values sample one fitted curve. Our observable is first inward C–C passage to 2.60 Å within 4 ps on a singlet entrance surface. We prescribed two methyl radicals and assumed an unpolarized singlet fraction of 1/4. The simulation includes neither an imposed yield nor a stabilization mechanism. A crossing cannot establish stable ethane formation.

## What improved

From 8,192 independent sampling launches we selected one geometry per path for 96 training and 48 test cases. We used counterpoise-corrected CASSCF plus SC-NEVPT2/aug-cc-pVDZ on the CPU. Central differences of displaced electronic energies give two interaction force projections per geometry. The GPU evaluates the fitted potential and its analytic Cartesian gradients.

| Fresh test, RMS error | Stage 3 | Fresh energies | Energies and forces | Target |
|---|---:|---:|---:|---:|
| 37 weak interactions, meV | 6.30 | 2.42 | **2.28** | <5 |
| 48 radial projections, eV/Å | 0.0931 | 0.0265 | **0.0182** | <0.05 |
| 48 other projections pooled, eV/Å | 0.0917 | 0.0283 | **0.0268** | <0.05 |

The [full validation results](evidence/forces/checks.json) show important limits. Across all 48 energies the new RMS error was 6.47 meV. The separate C–H stretch subset worsened from 0.0221 to 0.0516 eV/Å. On the earlier Stage 3 test distribution, weak-interaction error fell from 10.60 to 5.65 meV, still above the 5 meV target. The new tests establish accuracy for particular projections on this sample. They leave uncertainty about other geometries and the electronic method itself.

## Where to investigate next

At 298 K, 5,094 trajectories reached 3.12 Å and 5,068 reached 2.60 Å. Changing forces only inside 3.12 Å cannot attract a pair that never reaches that distance. Even counting every outer visit and every unresolved path, the coefficient could reach only 3.81 on these draws. The lower edge of our comparison range is 5.23. [This bound held at all four temperatures](evidence/forces/diagnostics.json).

We also found an issue inside the radicals. At 714 K, 67% of crossings reached bending amplitudes beyond the original isolated-molecule scan. On 32 selected paths, [direct checks of the internal vibration model](evidence/forces/methods.md#isolated-radical-check-after-scoring) gave a Cartesian force error of 0.169 eV/Å RMS at peak bending. The influence on capture remains unknown.

The next useful test is to calculate interaction energies and torques from 3.12 to 5 Å with a larger basis and a different electronic method, including highly bent radicals. Check the internal vibration model on the same configurations. Cross-check the rate estimator with an independent treatment of the approach, such as the [variable reaction coordinate method used by Klippenstein and colleagues](https://pubmed.ncbi.nlm.nih.gov/16633594/). The present results cannot distinguish electronic-structure error, the treatment of nuclear motion and the assumptions connecting first passage to recombination.
