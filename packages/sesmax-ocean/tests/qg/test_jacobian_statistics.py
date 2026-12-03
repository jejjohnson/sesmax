"""The long-run statistics of Arakawa's Jacobian, against stored values (sesmax#109).

Dubinkina and Frank (2007) show that Arakawa's energy-conserving,
enstrophy-conserving and combined Jacobians give different long-run statistics
of unforced, inviscid flow, among them the fluctuation of the PV at a monitor
point. The barotropic QG model uses the combined (three-term) scheme, so the
same statistic of a small unforced, inviscid run is stored here: a change of
the scheme, or of anything it reads, moves it. The same run checks the two
invariants the scheme conserves, the energy ``E = -1/2 Σ ψ q`` and the
enstrophy ``Z = Σ q²`` over the interior cells.

The run has beta = 0. With beta and free-slip walls the enstrophy of the
relative PV is not an invariant (the beta term exchanges it with the planetary
part; it moved by 36 % over this run with the default beta), and the walls
make the total PV's enstrophy non-conservative too. ``E`` is conserved either
way. ``diagnose().kinetic_energy`` is not ``E``: it interpolates the velocities
to T, which damps the grid-scale energy, so it fell by 26 % over the run with
the default beta and by 8 % with beta = 0 while ``E`` held to 1e-13.

The run: a 16 by 16 basin of 1000 km, f0 at its default and beta = 0, a white
PV of 1e-5 1/s from seed 0, 20 000 steps of an hour (Tsit5), the PV at the
middle cell every 10 steps, the first 200 samples dropped. The values were
measured once with that run in float64.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sesmax_core.train import rollout
from sesmax_ocean.qg import BarotropicQG, BarotropicQGState


#: The standard deviation of q at the monitor point (1/s), as measured.
STORED_STD = 1.0863115899603777e-05
#: The number of batches the standard error is estimated from.
BATCHES = 20
#: The bound on the relative drift of E and Z over the run. The stepper's error
#: was measured at 2.8e-13 for both (in float64); the bound leaves a factor of
#: about 35 for another order of summation on another machine.
STEPPER_ERROR = 1.0e-11


@pytest.mark.slow
def test_the_pv_fluctuation_at_a_monitor_point_is_the_stored_one() -> None:
    with jax.enable_x64(True):
        model = BarotropicQG.create(
            nx=16,
            ny=16,
            Lx=1.0e6,
            Ly=1.0e6,
            coriolis_gradient=0.0,
            lateral_viscosity=0.0,
            bottom_drag=0.0,
            wind_amplitude=0.0,
        )
        q = 1.0e-5 * jax.random.normal(jax.random.key(0), model.grid.shape)
        state = model.apply_boundary_conditions(
            BarotropicQGState(potential_vorticity=q)
        )
        run = jax.jit(
            lambda s: rollout(
                model,
                s,
                dt=3600.0,
                n_steps=20_000,
                save_every=10,
                include_initial=True,
            )
        )
        trajectory = run(state).potential_vorticity
        psi = jax.vmap(model._invert_pv)(trajectory)
        interior = (slice(None), slice(1, -1), slice(1, -1))
        energy = np.asarray(
            -0.5 * jnp.sum(psi[interior] * trajectory[interior], axis=(-2, -1))
        )
        enstrophy = np.asarray(jnp.sum(trajectory[interior] ** 2, axis=(-2, -1)))
        # The first saved state is the initial one, then the 200 dropped.
        samples = np.asarray(trajectory[201:, 8, 8])

    # With beta = 0 both invariants hold to the stepper's error.
    assert np.abs(energy / energy[0] - 1.0).max() < STEPPER_ERROR
    assert np.abs(enstrophy / enstrophy[0] - 1.0).max() < STEPPER_ERROR

    statistic = samples.std()
    # The samples are correlated in time, so the standard error comes from the
    # spread of the statistic over BATCHES consecutive batches (batch means),
    # not from the number of samples. Four standard errors bound a draw of the
    # statistic with a two-sided probability of about 6e-5 of a false alarm, so
    # a run on another machine whose chaotic trajectory has parted from this
    # one still passes, and a change of the scheme that moves the statistic by
    # more than its sampling error does not.
    batches = samples.reshape(BATCHES, -1).std(axis=1)
    standard_error = batches.std(ddof=1) / np.sqrt(BATCHES)
    assert abs(statistic - STORED_STD) < 4.0 * standard_error
    assert bool(np.isfinite(statistic))
