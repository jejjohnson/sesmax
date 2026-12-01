"""Means carried by the solve: the state is unchanged, and the means are right."""

from __future__ import annotations

import dataclasses

import diffrax as dfx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sesmax_core import Accumulated, AccumulatedState, Model
from sesmax_testing import L96State, Lorenz96


@pytest.fixture(autouse=True)
def _float64():
    with jax.enable_x64(True):
        yield


QUANTITIES = {
    "x0": lambda s: s.x[0],
    "energy": lambda s: 0.5 * jnp.mean(s.x**2),
}


def _chaotic() -> tuple[Lorenz96, L96State]:
    """Lorenz-96 with 40 variables, on its attractor."""
    model = Lorenz96.create(F=8.0)
    rng = np.random.default_rng(0)
    state = L96State(x=jnp.asarray(8.0 + rng.normal(size=40)))
    end = model.integrate(state, 0.0, 5.0, 0.01)
    return model, L96State(x=end.ys.x[-1])


def _last(solution: dfx.Solution):
    return jax.tree.map(lambda y: y[-1], solution.ys)


def _means(model: Model, state: L96State, window: float, dt: float) -> dict:
    bar = Accumulated.create(model, QUANTITIES)
    steps = round(window / dt)
    end = _last(bar.integrate(bar.init(state), 0.0, window, dt, max_steps=steps + 1))
    return {k: float(v) for k, v in bar.means(end, window).items()}


def test_the_state_is_the_model_s_own_bit_for_bit() -> None:
    model, state = _chaotic()
    plain = _last(model.integrate(state, 0.0, 5.0, 0.01))
    bar = Accumulated.create(model, QUANTITIES)
    accumulated = _last(bar.integrate(bar.init(state), 0.0, 5.0, 0.01))
    np.testing.assert_array_equal(accumulated.state.x, plain.x)


@pytest.mark.slow
@pytest.mark.parametrize("window", [1.0, 5.0])
def test_the_means_of_the_design_table(window: float) -> None:
    """The accumulated mean is close to a fine solve's and beats snapshot means.

    The design page measured errors of at most 3e-7 for the accumulated mean of
    x_0 and of the energy, and of 0.0028 to 0.037 for the mean of snapshots every
    0.05. The bound 1e-6 is a few times the largest measured accumulated error.
    """
    model, state = _chaotic()
    dt = 0.01
    reference = _means(model, state, window, dt / 16)
    accumulated = _means(model, state, window, dt)
    saves = model.integrate(
        state,
        0.0,
        window,
        dt,
        saveat=dfx.SaveAt(ts=jnp.linspace(0.05, window, round(20 * window))),
    )
    snapshots = {
        name: float(jnp.mean(jax.vmap(g)(saves.ys))) for name, g in QUANTITIES.items()
    }
    for name in QUANTITIES:
        error = abs(accumulated[name] - reference[name])
        assert error < 1e-6, (name, error)
        assert error < abs(snapshots[name] - reference[name]), name


def test_a_mean_is_the_integral_over_the_window_and_reset_starts_anew() -> None:
    model = Lorenz96.create(F=8.0)
    bar = Accumulated.create(model, {"one": lambda s: jnp.ones(())})
    end = _last(bar.integrate(bar.init(L96State(x=jnp.ones(8))), 0.0, 2.0, 0.1))
    np.testing.assert_allclose(end.integrals["one"], 2.0)
    np.testing.assert_allclose(bar.means(end, 2.0)["one"], 1.0)
    fresh = bar.reset(end)
    assert float(fresh.integrals["one"]) == 0.0
    np.testing.assert_array_equal(fresh.state.x, end.state.x)


def test_it_needs_a_quantity() -> None:
    with pytest.raises(ValueError, match="at least one quantity"):
        Accumulated.create(Lorenz96.create(F=8.0), {})


def test_an_imex_model_is_refused() -> None:
    class Split(Lorenz96):
        def build_terms(self) -> dfx.AbstractTerm:
            term = super().build_terms()
            return dfx.MultiTerm(term, term)

    model = Lorenz96.create(F=8.0)
    split = Split(**{f.name: getattr(model, f.name) for f in dataclasses.fields(model)})
    bar = Accumulated.create(split, QUANTITIES)
    with pytest.raises(ValueError, match="one ODETerm"):
        bar.build_terms()


def test_its_state_is_a_pytree_of_both() -> None:
    state = Accumulated.create(Lorenz96.create(F=8.0), QUANTITIES).init(
        L96State(x=jnp.ones(4))
    )
    assert isinstance(state, AccumulatedState)
    assert set(state.integrals) == {"x0", "energy"}
    assert len(jax.tree.leaves(state)) == 3
