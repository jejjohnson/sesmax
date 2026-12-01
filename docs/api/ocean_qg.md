# Ocean: QG models

The quasi-geostrophic models, moved from somax. Each reproduces somax's tendencies, end states and diagnostics to a relative 1e-12 in float64 (`packages/sesmax-ocean/tests/qg/test_equal_to_somax.py`), except beside land: no operation of gridax reads a dry cell, so the Laplacian takes no flux through a coast, and the rotated gradient averages the wet cells around a corner. somax's finitevolX read what land held there.

## The spectral energy budget

`spectral_energy_budget(model, state)` splits the energy of a layered QG state, `E = -(1/2) Σₖ (Hₖ/H) ∫ ψₖ qₖ dA`, over rings of wavenumber, and says how fast each term of the tendency changes each ring: the kinetic and potential energy carried across scales by the Jacobian, the Rossby waves, the wind, the bottom drag and the lateral viscosity. The basin has walls, so the transform is the sine transform on which the PV inversion works (DST-I, `gridax.solvers.dstn`), not the periodic Fourier transform of pyqg or of diagnostix's spectra.

`residual` is the rate from the model's whole tendency minus the sum of the named terms. It is round-off, measured at 5e-16 of the largest term of a ring on a random two-layer state, and the tests bound it at 1e-14. `imbalance` is the net rate over the sum of the terms' magnitudes; how small it must be for a run to count as equilibrated has not been measured yet, so no threshold is set.

::: sesmax_ocean.qg
