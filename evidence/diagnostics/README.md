# Diagnostics from superseded attempts

These folders preserve partial histories from two interrupted pulse parameter sweeps. Some low-abundance, stiff systems made the numerical Jacobian unstable or stalled. These partial outputs have no scientific weight. The completed sweep in `../pulses` uses Radau, derivatives assembled with Cantera, explicit breakpoints and an evaluation budget. All 49 cases completed.

The file `../quantum/2500.failure.json` records an early unsuccessful unrestricted Hartree–Fock attempt. Newton iteration and alternative reference checks are described in the main report. The old gradient calculations in the parent tree are retained separately from the corrected runs under `revised/evidence`.
