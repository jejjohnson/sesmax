"""An estimate in a loop over windows compiles in the first one only (sesmax#541)."""

from __future__ import annotations

import dataclasses
from typing import Any, ClassVar

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optimistix as optx
import pytest

from sesmax_experiment.monitor import CostMonitor
from sesmax_experiment.problem import (
    Gaussian,
    LeastSquares,
    Minimise,
    Observations,
    Problem,
    TimeWindow,
    estimate,
)


class _Decay(eqx.Module):
    """x ← a x, which counts how often JAX traces it: once or more per compilation."""

    rate: Any
    traced: ClassVar[list[int]] = []

    def step(self, state: Any, dt: Any, *, t0: Any = 0.0, adjoint: Any = None) -> Any:
        del dt, t0, adjoint
        self.traced.append(1)
        return self.rate * state


def _seen(state: Any) -> Any:
    return state


def _window(values: np.ndarray) -> Problem:
    background = jnp.asarray(values[0])
    return Problem(
        model=_Decay(jnp.asarray(0.9)),
        state=background,
        window=TimeWindow(dt=1.0, n_steps=len(values)),
        observations=Observations(jnp.asarray(values), 0.5, _seen),
        unknowns={"state": Gaussian(background, 1.0)},
        adjoint=dfx.DirectAdjoint(),
    )


@pytest.mark.parametrize(
    "method",
    [
        Minimise(optx.BFGS(rtol=1e-8, atol=1e-8)),
        Minimise(optx.BFGS(rtol=1e-8, atol=1e-8), monitors=[CostMonitor()]),
        LeastSquares(optx.LevenbergMarquardt(rtol=1e-8, atol=1e-8)),
    ],
    ids=["minimise", "watched", "least squares"],
)
def test_windows_of_one_shape_compile_once(method: Any) -> None:
    draw = np.random.default_rng(0)
    with jax.enable_x64(True):
        estimate(_window(draw.normal(size=(4, 3))), method=method)
        first = len(_Decay.traced)
        values = draw.normal(size=(4, 3))
        found = estimate(_window(values), method=method)
        assert first > 0
        assert len(_Decay.traced) == first

        # and the second window has its own answer: xₜ = aᵗ x₀ with x₀ ~ N(y₁, 1)
        powers = 0.9 ** np.arange(1, 5)
        precision = 1.0 + np.sum(powers**2) / 0.5**2
        mean = (values[0] + powers @ values / 0.5**2) / precision
        np.testing.assert_allclose(found.estimate["state"], mean, rtol=1e-6)
        np.testing.assert_allclose(jnp.diag(found.covariance), 1.0 / precision)


@pytest.mark.parametrize(
    "method",
    [
        Minimise(optx.BFGS(rtol=1e-8, atol=1e-8)),
        LeastSquares(optx.LevenbergMarquardt(rtol=1e-8, atol=1e-8)),
    ],
    ids=["minimise", "least squares"],
)
def test_the_control_is_the_same_inside_a_jit_and_outside(method: Any) -> None:
    """A jit sorts the keys of a dict, and here "state" comes before "rate"."""
    with jax.enable_x64(True):
        values = 2.0 * 0.8 ** np.arange(1, 5)[:, None] * np.ones((1, 3))
        problem = _window(values)
        priors = {"state": problem.unknowns["state"], "rate": Gaussian(0.9, 0.1)}
        problem = dataclasses.replace(problem, unknowns=priors)
        assert list(problem.unknowns) == ["state", "rate"]
        found = estimate(problem, method=method)
        np.testing.assert_allclose(problem.cost(found.white), found.cost_end)
        decoded = problem.decode(found.white)
        np.testing.assert_allclose(decoded["state"], found.estimate["state"])
        spread = problem.unknown_covariance(found.white, found.covariance)
        assert spread["state"].shape == (3, 3)
        assert spread["rate"].shape == (1, 1)
