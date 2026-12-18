# Stage 5 prospective comparison

The four values from the [published fit](https://pubmed.ncbi.nlm.nih.gov/25973698/) are already known. Neither kinetics nor yields enter training, model selection or choice of dividing surface. Freeze the model before scoring the held-out data and kinetics. Report both predictions even when they disagree. Neither measures survival of ethane.

## Electronic tests

Retain Stage 4's force-trained model as control. Use counterpoise-corrected singlet SC-NEVPT2/aug-cc-pVTZ with RI correlation integrals for 28 Stage 4 training configurations, fitting the change from the corresponding double-zeta calculations. Use seven fixed Stage 3 triple-zeta controls including the far reference to check RI against conventional integrals. Three controls were used in development. Use a smooth transition to isolated-molecule dispersion and quadrupole terms outside the collision region. Fit a damped permutation-invariant anharmonic intramolecular correction to 192 new frozen-core UMP2 energies and their analytic gradients. Keep the equilibrium Hessian fixed.

Use the geometries and splits in pivot_quantum.py. Test 16 independent thermal pairs over 3.25–7.25 Å, four central radial derivatives and 64 independent isolated methyl geometries including 16 large bends. Also report the old 64-frame audit separately. Require RI discrepancies below 0.5 meV, weak-pair (|E| < 0.2 eV) RMS error below 5 meV, radial RMS below 0.05 eV/Å, and lower RMS errors than Stage 4 for both the outer (R ≥ 4.6 Å) energy and isolated Cartesian forces. Report all errors. A failed check makes the rate comparison exploratory.

## Dynamics

At 292, 298, 500 and 714 K use 16,384 new flux-weighted GPU launches per case, seed 5962107, 10 Å incident disk, 0.125 fs steps, 4 ps horizon. Compare Stage 4, the intermolecular update alone and the combined model with its own thermal distribution. Use common random numbers. Count first C–C passage to 2.60 Å. Bound unfinished or guarded paths, check sensitivity to the crossing radius, compare 2,048 combined trajectories per temperature at half step and replay at least 128 per temperature in double precision. No forced reaction, cooling, orientation selection or impact filtering.

## Independent statistical calculation

Use classical canonical variable reaction coordinate transition state theory (VRC-TST) on the same combined potential, with separate thermal draws and no trajectory outcomes. Vary the common displacement of two pivots per radical along its hydrogen-plane normal, including zero, and vary the nearest interfragment pivot distance. Count only exposed facets of the union of spheres. Require enclosure of the 2.60 Å region. Include the flexible mass metric. Minimize the thermally averaged one-way flux over this family using at least 8,192 draws per temperature. Evaluate the selected and best zero-offset surfaces on at least 32,768 independent draws. Report sampling precision and boundary optima. No fitted recrossing factor.

Use the event coefficient in cm³ molecule⁻¹ s⁻¹ with singlet weight 1/4 and unordered pair factor 1/2 in both calculations. Report ratios, endpoint exponent, geometric mean fold error and sampling intervals. As in Stage 4, compare each method separately to the published central curve and require all four estimates within the scaled prefactor range (±0.43/5.66) to call it quantitative agreement. This is a descriptive benchmark against one known fit, with no claim of independent experimental validation.
