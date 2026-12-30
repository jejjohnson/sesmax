"""The loss of a gas to an oxidant: known rates, exact decay, balance, gradients."""

from __future__ import annotations

import diffrax as dfx
import equinox as eqx
import gridax
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from param_calls import Tracer

from sesmax_core import Covariates, InterpolatedForcing
from sesmax_param.parameterizations import HarmonicDiffusion, OxidantLoss


YEAR = 365.25 * 86400.0  # seconds


class _Air(eqx.Module):
    methane: jax.Array
    other: jax.Array


def _loss(oxidant=1e6, temperature=272.0, promoted=()) -> OxidantLoss:
    air = Covariates(
        {"oxidant": oxidant, "temperature": temperature}, promoted=promoted
    )
    return OxidantLoss.methane_by_hydroxyl(air, fields=("q",))


def _lifetime(term: OxidantLoss, t: float = 0.0) -> np.ndarray:
    """``q / (-dq/dt)`` in years."""
    return np.asarray(-1.0 / term(t, Tracer(q=jnp.array(1.0))).q / YEAR)


def _run(term, state, years: float, steps: int):
    return dfx.diffeqsolve(
        dfx.ODETerm(term),
        dfx.Tsit5(),
        0.0,
        years * YEAR,
        years * YEAR / steps,
        state,
    ).ys


@pytest.mark.parametrize("temperature", [220.0, 272.0, 298.0])
def test_the_rate_constant_is_the_published_formula(temperature):
    # k = 2.45e-12 exp(-1775 / T), Burkholder et al. (2015); written out here
    # in kelvin, where the term goes through joules and the gas constant.
    expected = 2.45e-12 * np.exp(-1775.0 / temperature)
    got = -_loss(1.0, temperature)(0.0, Tracer(q=jnp.array(1.0))).q
    np.testing.assert_allclose(got, expected, rtol=1e-12)


def test_the_rate_constant_at_room_temperature():
    # Hand-computed: 1775 / 298 = 5.95638, exp(-5.95638) = 2.5892e-3, times
    # 2.45e-12 = 6.34e-15 cm³/(molecule s).
    got = -_loss(1.0, 298.0)(0.0, Tracer(q=jnp.array(1.0))).q
    np.testing.assert_allclose(got, 6.34e-15, rtol=1e-3)


def test_a_pulse_decays_with_its_lifetime():
    term = _loss()
    tau = float(_lifetime(term))
    # q(t) = q₀ exp(-t / τ)
    out = _run(term, Tracer(q=jnp.array(1900.0)), years=2.0 * tau, steps=200)
    np.testing.assert_allclose(out.q, 1900.0 * np.exp(-2.0), rtol=1e-9)


def test_a_box_with_emissions_settles_at_emission_times_lifetime():
    term = _loss()
    tau = float(_lifetime(term)) * YEAR
    emission = 200.0 / YEAR

    def tendency(t, state, args):
        return Tracer(q=term(t, state).q + emission)

    # M(t) = Eτ + (M₀ - Eτ) exp(-t / τ)
    t = 3.0 * tau
    out = _run(tendency, Tracer(q=jnp.array(0.0)), years=t / YEAR, steps=300)
    np.testing.assert_allclose(out.q, emission * tau * (1 - np.exp(-3.0)), rtol=1e-9)


def test_only_the_named_fields_are_lost():
    air = Covariates({"oxidant": 1e6, "temperature": 272.0})
    state = _Air(methane=jnp.ones(3), other=jnp.ones(3))
    out = OxidantLoss.methane_by_hydroxyl(air)(0.0, state)
    assert (out.methane < 0).all()
    np.testing.assert_array_equal(out.other, 0.0)


def test_the_loss_is_pointwise_in_a_column():
    temperature = jnp.array([290.0, 250.0, 220.0])[:, None, None]
    out = _loss(1e6, temperature)(0.0, Tracer(q=jnp.ones((3, 4, 5)))).q
    assert out.shape == (3, 4, 5)
    for level, kelvin in enumerate((290.0, 250.0, 220.0)):
        one = _loss(1e6, kelvin)(0.0, Tracer(q=jnp.array(1.0))).q
        np.testing.assert_allclose(out[level], one, rtol=1e-12)


def test_the_oxidant_is_read_at_its_time():
    # Twice the OH halfway through the record: half the lifetime.
    ts = jnp.array([0.0, 1.0, 2.0])
    record = InterpolatedForcing.from_data(ts, jnp.array([1e6, 2e6, 1e6]))
    term = _loss(record)
    np.testing.assert_allclose(_lifetime(term, 1.0), _lifetime(term, 0.0) / 2)


def test_the_tracer_mass_falls_by_the_loss_alone():
    # Diffusion between closed walls moves the gas and removes none, so with a
    # uniform rate the total follows Σq(t) = Σq(0) exp(-t / τ) for any pattern.
    grid = gridax.CartesianCGrid2D.from_interior(16, 12, 16.0, 12.0)
    term = _loss()
    tau = float(_lifetime(term))
    model = term + HarmonicDiffusion(0.1 / YEAR, fields=("q",), grid=grid)
    q = jnp.zeros(grid.shape).at[4:7, 5:9].set(1.0)
    out = _run(model, Tracer(q=q), years=tau, steps=200).q
    np.testing.assert_allclose(out.sum(), q.sum() * np.exp(-1.0), rtol=1e-9)
    assert float(jnp.abs(out / out.sum() - q / q.sum()).max()) > 1e-3  # it did spread


def test_a_tracer_on_a_c_grid_keeps_its_point():
    grid = gridax.CartesianCGrid2D.from_interior(4, 3, 4.0, 3.0)
    q = gridax.CField(jnp.ones(grid.shape), ("y", "x"), loc="T")
    out = _loss()(0.0, Tracer(q=q)).q
    assert out.stagger == q.stagger
    np.testing.assert_allclose(out.data, _loss()(0.0, Tracer(q=jnp.array(1.0))).q)


def test_the_gradient_reaches_the_constants():
    state = Tracer(q=jnp.array(1900.0))
    term = _loss()
    grads = eqx.filter_grad(lambda f: f(0.0, state).q)(term)
    value = float(term(0.0, state).q)
    # ∂/∂A = value / A and ∂/∂E_a = -value / (R T)
    np.testing.assert_allclose(grads.prefactor, value / 2.45e-12, rtol=1e-12)
    np.testing.assert_allclose(grads.barrier, -value / (8.314462618 * 272.0), rtol=1e-9)


def test_the_gradient_reaches_the_oxidant_only_when_promoted():
    state = Tracer(q=jnp.array(1900.0))

    def grad(term):
        grads = eqx.filter_grad(lambda f: f(0.0, state).q)(term)
        return float(grads.surroundings.fields["oxidant"])

    assert grad(_loss()) == 0.0
    known = _loss(promoted=("oxidant",))
    np.testing.assert_allclose(grad(known), known(0.0, state).q / 1e6, rtol=1e-12)


@pytest.mark.parametrize("empty", [0.0, jnp.nan])
def test_a_cell_without_air_loses_nothing(empty):
    temperature = jnp.array([empty, 272.0])
    term = _loss(jnp.array([empty, 1e6]), temperature, promoted=("temperature",))
    state = Tracer(q=jnp.array([empty, 1.0]))
    out = term(0.0, state).q
    assert out[0] == 0.0
    np.testing.assert_allclose(out[1], _loss()(0.0, Tracer(q=jnp.array(1.0))).q)
    grads = eqx.filter_grad(lambda f: f(0.0, state).q.sum())(term)
    assert all(jnp.isfinite(leaf).all() for leaf in jax.tree.leaves(grads))
    assert grads.barrier != 0.0


def test_it_runs_under_jit_and_vmap():
    term = _loss()
    q = jnp.array([0.0, 1.0, 1900.0])
    out = jax.vmap(lambda x: eqx.filter_jit(term)(0.0, Tracer(q=x)).q)(q)
    np.testing.assert_allclose(out, term(0.0, Tracer(q=q)).q, rtol=1e-12)


def test_the_surroundings_must_name_both_fields():
    with pytest.raises(ValueError, match="temperature"):
        OxidantLoss.methane_by_hydroxyl(Covariates({"oxidant": 1e6}))
