# Stage 4 protocol

Can projected electronic forces improve a model of two methyl radicals approaching each other? The laboratory fit and Stage 3 errors are known. We will freeze the predictors before scoring the new quantum test points or calculating new rate estimates. No kinetic measurement enters training, parameter selection, trajectory generation or stopping.

## Separate geometry and kinetics samples

The [Stage 3 potential](../flexible/potential.json) generated two new sampling pools on Metal. For each of 292, 298, 500 and 714 K we used 1,024 launches with seed 165720 + T for training, and another 1,024 with seed 728250 + T for validation. We selected a single configuration per trajectory. For each temperature use four training and two test cases in each of six strata. Take the first eligible indices. Crossings supply disjoint paths sampled on first approach to 2.66, 3.12 or 3.65 Å. Escaping paths supply their closest coordinates for minimum separations in [2.90,3.60), [3.60,4.20) or [4.20,5.50) Å. No geometry is moved to match a target radius. These samples deliberately include close encounters. Do not infer rate fractions from them.

Use the same counterpoise-corrected singlet CASSCF(2,2) plus SC-NEVPT2/aug-cc-pVDZ interaction as Stage 3. For every center compute negative central energy differences at ±0.004 Å along two directions. The first translates a radical along the carbon axis. The second cycles through tilt, umbrella, lateral translation and a C–H stretch. These are projections, not full Cartesian force vectors. Repeat at half displacement for the first training case per stratum and temperature. Retain failures and convergence information. Keep prior test geometries out of training.

## Controls and decision

Use the original flexible model, an update with fresh center energies only, and an update with both energies and force projections. Use identical center geometries and the same candidate model family in the two updates. Select regularization on training folds only. The force-trained update is the primary candidate regardless of its kinetic score. Do not substitute the control if it happens to be closer. Compare held-out interaction energies, force errors, stratum errors and the original Stage 3 reserved cases as a separate regression check.

Require RMS error below 5 meV for fresh test energies with magnitude below 0.2 eV and below 0.05 eV/Å separately for the radial and pooled other projections. Report errors for all 48 geometries. Report numerical forces checked against energy derivatives, timestep sensitivity, CPU/GPU agreement, excessive deformation and unfinished launches. Failed electronic criteria make any rates exploratory.

## Rate test

Use a separate seed 4072591, 32,768 new encounters per temperature per model, identical incident draws across the three potentials and scaled draws across temperatures. Integrate on the GPU at 0.125 fs, with a matched 0.0625 fs subset of at least 2,048 per temperature for the primary candidate. Keep the Stage 3 free thermal sampling, 8 Å launch, 4 ps limit, 2.60 Å first inward crossing, 2.75 and 2.90 Å sensitivity counts, and the event coefficient with the same 1/4 singlet and 1/2 pair factors. No orientation or impact selection, steering, imposed cooling, product or yield. Count unresolved trajectories separately and bound their effect.

Compare with the [Sangwan et al. fit](https://pubmed.ncbi.nlm.nih.gov/25973698/) using ratios, sampling intervals, endpoint temperature exponent and geometric mean fold error. An improvement in fold error alone cannot validate the model. To claim quantitative agreement also require all four estimates to fall within the published prefactor range scaled by the fitted power law. This is a descriptive comparison to a single known reference. The first-passage proxy does not simulate stabilization or permanent bonds.
