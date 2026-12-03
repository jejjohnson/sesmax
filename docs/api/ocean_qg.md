# Ocean: QG models

The quasi-geostrophic models, moved from somax. Their tendencies, end states and diagnostics are held to stored reference arrays at a relative 1e-12 in float64 (`packages/sesmax-ocean/tests/qg/test_reference.py`). They differ from somax's beside land: no operation of gridax reads a dry cell, so the Laplacian takes no flux through a coast, and the rotated gradient averages the wet cells around a corner. somax's finitevolX read what land held there.

## The Jacobian

`BarotropicQG` and `BaroclinicQG` advect the PV with Arakawa's (1966) Jacobian, the average of three forms, which conserves energy and enstrophy in the discrete sum (`gridax.arakawa_jacobian`). A run's manifest records it as `"jacobian": "arakawa_three_term"` (`Component.describe_numerics`). Dubinkina and Frank (2007) show that the energy-conserving, enstrophy-conserving and combined schemes give different long-run statistics of unforced, inviscid flow; gridax offers only the combined one. `packages/sesmax-ocean/tests/qg/test_jacobian_statistics.py` stores one such statistic, the fluctuation of the PV at a monitor point of a small unforced, inviscid run with β = 0, and bounds it by four of its own standard errors (from batch means). The same run checks that the energy $-\frac{1}{2}\sum \psi q$ and the enstrophy $\sum q^2$ hold to the stepper's error. The run has β = 0 because with β and free-slip walls the enstrophy of the relative PV is not an invariant (the β term exchanges it with the planetary part), and the walls make the total PV's enstrophy non-conservative too; the energy $-\frac{1}{2}\sum \psi q$ is conserved either way. `diagnose().kinetic_energy` interpolates the velocities to T, which damps the grid-scale energy, so it is not the invariant the scheme conserves.

## The spectral energy budget

`spectral_energy_budget(model, state)` splits the energy of a layered QG state, `E = -(1/2) Σₖ (Hₖ/H) ∫ ψₖ qₖ dA`, over rings of wavenumber, and says how fast each term of the tendency changes each ring: the kinetic and potential energy carried across scales by the Jacobian, the Rossby waves, the wind, the bottom drag and the lateral viscosity. The basin has walls, so the transform is the sine transform on which the PV inversion works (DST-I, `gridax.solvers.dstn`), not the periodic Fourier transform of pyqg or of diagnostix's spectra.

`residual` is the rate from the model's whole tendency minus the sum of the named terms. It is round-off, measured at 5e-16 of the largest term of a ring on a random two-layer state, and the tests bound it at 1e-14. `imbalance` is the net rate over the sum of the terms' magnitudes; how small it must be for a run to count as equilibrated has not been measured yet, so no threshold is set.

::: sesmax_ocean.qg
