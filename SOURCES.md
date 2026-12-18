# Sources, data and numerical conventions

## Physical inputs

The reference column follows the model used in [Ranjan and Sasselov, 2017](https://doi.org/10.1089/ast.2016.1519). Its epoch-zero profiles, cross sections and embedded solar archive come from the [pinned repository](https://github.com/sukritranjan/ranjansasselov2016b/tree/cbe45907d7aeb4ae1de1380be9b3b57df7a46ede). The stellar model is [Claire et al., 2012](https://doi.org/10.1088/0004-637X/757/1/95). The inputs describe one possible Earth 3.9 billion years ago. They are modeled profiles, subject to substantial uncertainty.

The [Photochem data archive](https://github.com/Nicholaswogan/photochem_clima_data/tree/89aa8d65ec03dbbe706cefa970bed4c9fc81231d) supplies wavelength-dependent cross sections, channel yields and rate constants for excited oxygen. The local [metadata](inputs/photo/metadata.yaml), [bibliography](inputs/photo/bib.bib) and [reaction source](inputs/photo/zahnle_earth.yaml) identify the underlying evaluations. The code uses a subset of the reactions. The direct-plus-diffuse calculations use independent implementations of scalar plane-parallel radiative transfer. For background on the discrete ordinate equations see the [DISORT report](https://web.gps.caltech.edu/~vijay/Papers/RT%20Models/DISORT%20Report.pdf). Origins does not invoke DISORT.

[Modern triggered-lightning measurements](https://doi.org/10.1029/2005GL025141) give a scale of 1–10 kJ/m of electrical input over the first roughly 50 μs. The mechanical line energy, radius, adiabatic index and deposition duration here are scenarios. The measurements do not establish a mechanical conversion efficiency or the duration of a Hadean flash.

The neutral rate calculation uses the `gri30.yaml` distributed in Cantera 3.2.0. The [Cantera description](https://cantera.org/stable/examples/input/index.html) identifies GRI-Mech 3.0 as a combustion and NOx mechanism. Application to a humid, nitrogen-rich, oxygen-poor shock is exploratory. It supplies reactant distributions and a comparison network. A mechanism cannot discover reactions outside its species and pathway list.

## Energies, rates and reference checks

- [Varga et al., 2021](https://doi.org/10.1063/5.0039771) describe N + O₂ energy surfaces. The study compares polynomial and neural fits to related electronic data. The fits are correlated. The input surface for each draw is independent of its outcome.
- [Lin et al., 2016](https://doi.org/10.1063/1.4938241) describe the O + N₂ triplet surfaces. This study uses the two MEG2 implementations credited in their source headers. A complete fine-structure and electronic-transition treatment is outside the model.
- The [ChemPotPy archive](https://github.com/shuyinan/chempotpy/tree/c1a0e5b2afff84828019a2b19a4fb012ecf8704a) provides the Fortran surfaces and neural-fit parameters. Original files remain unchanged. `correct.py` repairs the angular derivative and optionally reuses same-geometry pair derivatives. `specialize.py` eliminates unused polynomial terms. `build_nn.py` adapts the entry point for reuse of loaded model weights. The changes operate on build copies. The [finite-difference audit](evidence/derivative_scan.csv) tests the pinned implementation only.
- [Fernandez, Goumri and Fontijn](https://doi.org/10.1021/jp972365k) measured nitrogen-atom depletion by O₂. At 1,200 K the comparison uses their 400–1,220 K fit, 2.0 × 10⁻¹⁸ T²·¹⁵ exp(−2557/T). The fitted rate refers to N loss. Identifying it with NO formation is an assumption.
- [Baulch et al., 2005, pp. 1131–1132](https://srd.nist.gov/jpcrdreprint/1.1748524.pdf#page=375) tabulate the low-temperature study and the 2,880 K inference by Livesey, Roberts and Williams. That high-temperature value depends on a flame model. The same evaluation recommends 9.7 × 10⁻¹⁵ T¹·⁰¹ exp(−3120/T) over 280–5,000 K. Its log-rate uncertainty is ±0.2 through 1,500 K, increasing to ±0.5 at 5,000 K. The [1994 evaluation](https://doi.org/10.1063/1.555953) used 1.5 × 10⁻¹⁴ T exp(−3270/T) for 298–5,000 K. Rate constants here use cm³ molecule⁻¹ s⁻¹ with T in kelvin. Both evaluations are comparisons, never calibration inputs.
- Independent electronic single points use [PySCF](https://pyscf.org/) with frozen-core unrestricted coupled cluster singles and doubles plus perturbative triples. The endpoint procedure, spin diagnostic and alternative restricted open-shell starting point are in `electronic.py`, `spin_check.py` and `restricted.py`.

- For the two approach paths, [PySCF CASSCF and AVAS](https://pyscf.org/user/mcscf.html) supply the multiconfigurational orbitals and [strongly contracted NEVPT2](https://pyscf.org/user/mrpt.html) adds a dynamic-correlation correction. The code in `approach.py` selects geometries and `multireference.py` evaluates them without changing the molecular dynamics.

## Input integrity and licenses

`inputs/catalog.json` lists upstream paths, commit IDs, Git blob hashes and SHA-256 values for the photochemical and potential data. `inputs/upstream` holds auxiliary upstream descriptions and interface notes. The [Photochem license](inputs/photo/LICENSE) is GPLv3. The [ChemPotPy license](inputs/pes/LICENSE) is Apache 2.0 and covers the associated alternative fit files. The [sky archive license](inputs/sky/LICENSE) is MIT. Preserve the license text and attribution when sharing those materials. No redistribution grant is made on behalf of third-party authors beyond their stated terms.

The compact sky arrays are already included. `inputs/sky/files.json` and `sha256.json` identify the upstream originals. `prepare_data.py` can rebuild those arrays from a flat directory of original source files after checking Git blob hashes. Its optional `--fetch` flag downloads missing upstream files. The solver, viewer, tests and reproduction commands use only local inputs after dependencies have been installed. Use a separate copy when regenerating inputs.

## Data dictionary

| Quantity | Meaning and units |
| --- | --- |
| Gas species columns | Mole fractions in a single Lagrangian parcel. Time is seconds from shock arrival, pressure is bar, density is kg m⁻³. Raw roundoff including tiny negative values is retained. |
| `energy_error_J_kg` | Enthalpy change minus integrated pressure work and any photon input, in J/kg. |
| `element_error` | Largest absolute change of any elemental mass fraction. |
| `photons.csv` | Photon flux through horizontal area per second, per 0.1 nm bin. Each ground term is downward incident. Reflected radiation is counted in transport. |
| `layers.csv` | Column production in the named one-kilometer layer, events or particles m⁻² s⁻¹. |
| `source_position` | Shock time in s, altitude in km for radiation, 0 as a placeholder for constant-temperature benchmarks. |
| `xyz_A`, `initial_v`, `final_v` | Cartesian coordinates in Å and velocities in Å/fs. Atom order O, O, N for N + O₂ and O, N, N for O + N₂. |
| `energies_eV` | Potential and kinetic, in eV. Different surfaces can have different energy zeros. |
| `partner` | Zero-based index of the atom chosen by the endpoint analysis. For misses it labels the closest or longest contact. |
| `internal_eV` | Relative kinetic energy plus the isolated pair energy minus the two separated atom energies. A negative value favors binding within that model. |
| `quality`, `resolved`, `exchange` | Separate energy/momentum, exit, and contact/product indicators. A reported repeat also requires agreement on partner across grids. |
| `strict_fs`, `duration_fs`, `loose_fs` | Longest contiguous spans at 1.45, 1.55 and 1.65 Å respectively. |
| `Wilson_95` | Two-sided 95% Wilson sampling interval. The constant-temperature benchmark scales it by collision flux. It does not cover model uncertainty. |
