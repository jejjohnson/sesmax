"""The spectral energy budget of the layered QG model (sesmax#104).

On a random two-layer state of a 16 by 16 basin, in float64: the energy of the
rings sums to the energy in physical space (the sine transform is orthonormal),
the named terms sum to the rate from the model's whole tendency (the residual
is round-off, measured at 5e-16 of the largest term of a ring), the three
advective terms carry energy between scales but sum to zero (Arakawa's Jacobian
conserves energy), with no forcing and no dissipation the total rate is
round-off, and the total rate is that of the energy over a short step of the
model, forward and back.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest
from gridax.schemes import WENO

from sesmax_ocean.qg import BaroclinicQG, BaroclinicQGState, spectral_energy_budget


_LAYERS = {"num_layers": 2, "H": (400.0, 600.0), "g_prime": (9.81, 0.025)}
#: Forced and dissipative, with a wind of the order of the others' effect.
_FORCED = {"lateral_viscosity": 100.0, "bottom_drag": 1.0e-7, "wind_amplitude": 1.0e-12}
#: The bound on round-off: the measured 5e-16, with room for another order of
#: summation on another machine.
_ROUND_OFF = 1.0e-14
#: The step of the finite difference in time (s), and the bound on its
#: truncation error relative to the rate (measured 1.7e-9).
_DT = 300.0
_STEP_ERROR = 1.0e-8


@pytest.fixture(autouse=True, scope="module")
def _float64():
    with jax.enable_x64(True):
        yield


def _budget(scheme=None, **params):
    model = BaroclinicQG.create(
        nx=16, ny=16, Lx=1.0e6, Ly=1.0e6, **_LAYERS, scheme=scheme, **params
    )
    q = 1.0e-5 * jax.random.normal(jax.random.key(0), (2, *model.grid.shape))
    state = model.apply_boundary_conditions(BaroclinicQGState(potential_vorticity=q))
    return model, state, spectral_energy_budget(model, state)


def _largest(budget) -> float:
    return float(max(jnp.abs(term).max() for term in budget.terms.values()))


@pytest.mark.slow
def test_the_rings_sum_to_the_energy_in_physical_space() -> None:
    model, state, budget = _budget()
    psi = model.diagnose(state).streamfunction
    psi = psi - psi[:, :1, :1]  # from the walls
    weights = model.strat.H / model.strat.H.sum()
    area = model.grid.spacing("x") * model.grid.spacing("y")
    energy = (
        -0.5 * area * jnp.sum(weights[:, None, None] * psi * state.potential_vorticity)
    )
    assert float(budget.energy.sum()) == pytest.approx(float(energy), rel=1e-12)
    assert budget.wavenumber.shape == budget.energy.shape


@pytest.mark.slow
@pytest.mark.parametrize("params", [{}, _FORCED], ids=["unforced", "forced"])
def test_the_residual_is_round_off(params) -> None:
    _, _, budget = _budget(**params)
    assert float(jnp.abs(budget.residual).max()) < _ROUND_OFF * _largest(budget)


def test_advection_moves_energy_between_scales_and_conserves_it() -> None:
    _, _, budget = _budget()
    advective = ("ke_flux_div", "ape_flux_div", "beta")
    for name in advective:
        assert float(jnp.abs(budget.terms[name]).max()) > 0.0
    total = sum(float(budget.terms[name].sum()) for name in advective)
    assert abs(total) < _ROUND_OFF * _largest(budget)


def test_unforced_and_inviscid_the_total_rate_is_round_off() -> None:
    _, _, budget = _budget(lateral_viscosity=0.0, bottom_drag=0.0, wind_amplitude=0.0)
    assert float(budget.imbalance) < _ROUND_OFF


def test_the_total_rate_is_the_rate_of_a_short_step() -> None:
    # The residual is small by construction (the terms are the tendency's own
    # pieces), so the total rate is checked against the energy of the model's
    # own steps: (E(dt) - E(-dt)) / (2 dt), one step forward and one back. A
    # central difference is second order in dt: the gap to the budget was
    # measured at 1.7e-9 of the rate at dt = 300 s and fell by four with each
    # halving of dt (6.7e-9 at 600 s, 4.1e-10 at 150 s), so it is truncation,
    # and _STEP_ERROR bounds it with a factor of six.
    model, state, budget = _budget(**_FORCED)
    rate = float(budget.tendency.sum())

    def energy(dt: float) -> float:
        stepped = model.step(state, dt)
        return float(spectral_energy_budget(model, stepped).energy.sum())

    difference = (energy(_DT) - energy(-_DT)) / (2.0 * _DT)
    assert difference == pytest.approx(rate, rel=_STEP_ERROR)
    assert rate == pytest.approx(
        sum(float(term.sum()) for term in budget.terms.values()), rel=_STEP_ERROR
    )


def test_forced_the_dissipation_drains_energy() -> None:
    _, _, budget = _budget(**_FORCED)
    assert float(budget.terms["bottom_drag"].sum()) < 0.0
    assert float(budget.terms["lateral_viscosity"].sum()) < 0.0


def test_a_scheme_is_a_term_of_its_own() -> None:
    _, _, arakawa = _budget(**_FORCED)
    _, _, weno = _budget(**_FORCED, scheme=WENO(5, variant="z"))
    assert "scheme" not in arakawa.terms
    # on noise at the grid scale the scheme takes energy out
    assert float(weno.terms["scheme"].sum()) < 0.0
    assert float(jnp.abs(weno.residual).max()) < _ROUND_OFF * _largest(weno)
