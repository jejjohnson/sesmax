"""The checks of derivatives: adjoint, gradient, convergence and horizon (sesmax#105).

Lorenz-96 with 40 variables from one random state, twenty steps of 0.01, and
the linear shallow-water toy on 16 x 16 cells, twelve steps of 600 s, both in
float64, as in the prototype of the testing design. Each check compiles a
solve through a window and its derivative, so every test here is slow.
"""

from __future__ import annotations

from typing import Any

import diffrax as dfx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import sesmax_testing as sxt
from sesmax_core import Model
from sesmax_core.train import rollout


pytestmark = pytest.mark.slow


def _lorenz(model: Model | None = None, **kw: Any) -> sxt.Case:
    with jax.enable_x64(True):
        x = jnp.asarray(np.random.default_rng(0).normal(size=40))
    settings = {"dt": 0.01, "n_steps": 20} | kw
    return sxt.Case(
        name="lorenz96",
        model=sxt.Lorenz96.create() if model is None else model,
        state=sxt.L96State(x=x),
        axes=("x",),
        ghosts=0,
        **settings,
    )


def _toy() -> sxt.Case:
    rng = np.random.default_rng(0)
    with jax.enable_x64(True):
        model = sxt.LinearShallowWater2D.create(nx=16, ny=16, Lx=1e6, Ly=1e6)
        h, u, v = rng.normal(size=(3, 18, 18))
        state = sxt.LinearSW2DState(
            h=jnp.asarray(h), u=jnp.asarray(0.1 * u), v=jnp.asarray(0.1 * v)
        )
    return sxt.Case(name="linear-swm", model=model, state=state, dt=600.0)


class _NoAdvectionGradient(Model):
    """Lorenz-96 whose advection is cut from the backward pass: a wrong gradient."""

    inner: Model

    def vector_field(self, t: Any, state: Any, args: Any = None) -> Any:
        """The same tendency, with a stop-gradient on the advection."""
        x = state.x
        advection = (jnp.roll(x, -1) - jnp.roll(x, 2)) * jnp.roll(x, 1)
        rest = self.inner.vector_field(t, state, args).x - advection
        return sxt.L96State(x=rest + jax.lax.stop_gradient(advection))

    def apply_boundary_conditions(self, state: Any) -> Any:
        """The ring has no boundary."""
        return state


@pytest.mark.parametrize("case", [_lorenz(), _toy()], ids=sxt.run_id)
def test_forward_and_reverse_mode_agree(case: sxt.Case) -> None:
    report = sxt.adjoint(case)
    report.raise_if_failed()
    assert report.value <= 1e-12


@pytest.mark.parametrize("case", [_lorenz(), _toy()], ids=sxt.run_id)
def test_the_gradient_has_slope_two(case: sxt.Case) -> None:
    report = sxt.gradient(case)
    report.raise_if_failed()
    assert all(abs(slope - 2.0) < 0.01 for slope in report.detail.values())


def test_a_wrong_gradient_has_slope_one() -> None:
    """The slopes climb to 1 as ε shrinks (0.84, 0.93, 0.97 measured)."""
    report = sxt.gradient(_lorenz(_NoAdvectionGradient(sxt.Lorenz96.create())))
    assert not report.passed
    slopes = list(report.detail.values())
    assert all(0.8 < slope < 1.1 for slope in slopes)
    assert abs(slopes[-1] - 1.0) < 0.05


@pytest.mark.parametrize(
    ("solver", "order"),
    [(dfx.Euler(), 1), (dfx.Heun(), 2), (dfx.Tsit5(), 5)],
    ids=["euler", "heun", "tsit5"],
)
def test_the_observed_order_is_that_of_the_scheme(solver: Any, order: int) -> None:
    """To t = 0.4 in steps of 0.1 down to 0.0125, against a run 16 times finer."""
    report = sxt.convergence(_lorenz(dt=0.1, n_steps=4, order=order), solver=solver)
    report.raise_if_failed()


def test_convergence_needs_an_order() -> None:
    with pytest.raises(ValueError, match="no order"):
        sxt.convergence(_lorenz())


def test_the_horizon_shrinks_as_the_change_grows() -> None:
    """From a state on the attractor, windows of 1 to 12 units of time."""
    case = _lorenz()
    with jax.enable_x64(True):
        start = rollout(case.model, case.state, dt=0.01, n_steps=2000).x[-1]
    on_attractor = _lorenz(n_steps=100)
    on_attractor = sxt.Case(
        name="lorenz96",
        model=on_attractor.model,
        state=sxt.L96State(x=start),
        dt=0.01,
        n_steps=100,
        axes=("x",),
        ghosts=0,
    )
    found = sxt.horizon(
        on_attractor, sizes=(1e-7, 1e-5, 1e-3), windows=(1, 2, 4, 8, 12)
    )
    horizons = [found[size] for size in (1e-7, 1e-5, 1e-3)]
    assert horizons[0] > 0.0
    assert horizons == sorted(horizons, reverse=True)
    assert horizons[0] > horizons[-1]


def test_the_recipe_adds_the_derivative_checks() -> None:
    assert sxt.checks_for(_lorenz())[-2:] == (sxt.adjoint, sxt.gradient)
    assert sxt.checks_for(_lorenz(order=5))[-1] is sxt.convergence
