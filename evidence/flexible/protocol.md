# Stage 3 protocol

The high-pressure temperature fit and earlier finite-pressure measurements are already known. This is an unfitted kinetic comparison, with no claim of blind validation. The controls are fixed before integrating any trajectories, inspecting reserved energies or computing new capture rates.

## Electronic inputs

- Keep the Stage 2 cc-pVDZ entrance energies as the small-basis baseline. Use new aug-cc-pVDZ counterpoise-corrected singlet CASSCF(2,2) plus strongly contracted NEVPT2 calculations for 128 rigid and 256 deformed configurations. Include the previous 36 augmented-basis sample and control geometries. Use aug-cc-pVTZ at selected separations and orientations as an independent basis sensitivity check only.
- Compute the isolated methyl equilibrium and local force constants with frozen-core UMP2/aug-cc-pVDZ. Use all six internal modes and a quartic umbrella potential. No force or energy data from the rate experiment enter the potential.
- Reserve 64 distorted configurations and ten pairs of radial displacements for scoring only. Summarize energy and radial derivative errors. For a quantitative interpretation require RMS error below 5 meV for held-out interactions with magnitude below 0.2 eV and below 0.05 eV/Å for the ten radial derivatives. Do not tune against these reserved values.

## Scattering

Use independently oriented methyl doublets at 292, 298, 500 and 714 K. Draw relative kinetic energy from the Maxwell flux distribution, uniform incoming area up to the 8 Å launch radius, and free rotation. The flexible radicals additionally sample classical internal coordinates and thermal velocities. The three calculations share incident translation and global orientations. Test the smaller and larger bases on rigid radicals, then the larger basis on flexible radicals. Compare at least 8,192 launches per temperature per model on Metal. No impact-parameter filtering, trajectory steering, cooling, thermostat, target bond or imposed yield. No product is constructed.

The primary observable is first inward C–C passage to 2.60 Å on the modeled singlet entrance surface. Stop there because the model is not trained to describe products. Also count crossings of 2.75 and 2.90 Å. Bound unresolved launches separately. Convert the fraction to an event coefficient using the sampled area, mean relative speed, 1/4 unpolarized singlet fraction and 1/2 identical-pair factor. Check the score against the previously known Sangwan high-pressure fit, with the endpoint temperature exponent and geometric mean fold error. Do not use finite-pressure measurements as high-pressure limits. Keep these first-passage rates separate from the Stage 2 variational rates.

Check time-step and precision sensitivity, energy drift and conservation. Report unphysical or unresolved paths. If conclusions depend on the chosen crossing distance, the electronic basis or the interpolant, report that limitation. The experiment does not claim a stable covalent bond or a measured sticking probability.
