"""The energy budgets, the contraction and the rest states of the Lorenz systems.

What makes them testbeds for data assimilation is that their quadratic terms only
move energy between the variables, and that every volume of states shrinks at a
known rate. Lorenz-96 has 5 variables here, the two-tier one 5 slow and 10 fast:
with 4, two cells on and two cells back are the same one.
"""

from __future__ import annotations

from typing import Any

import pytest


pytest.importorskip("noether")

import jax
import jax.numpy as jnp

from sesmax_testing import (
    L63Params,
    L63State,
    L96Params,
    L96State,
    L96TParams,
    L96TState,
    Lorenz63,
    Lorenz96,
    Lorenz96t,
)

from ._scalars import claim


def _lorenz63(sigma: Any, rho: Any, beta: Any, x: Any, y: Any, z: Any) -> Any:
    """The tendency of Lorenz-63."""
    model = Lorenz63(params=L63Params(sigma=sigma, rho=rho, beta=beta))
    return model.vector_field(0.0, L63State(x=x, y=y, z=z))


def _lorenz96(F: Any, x: Any) -> Any:
    """dx/dt of Lorenz-96."""
    return Lorenz96(params=L96Params(F=F)).vector_field(0.0, L96State(x=x)).x


def _two_tier(F: Any, h: Any, b: Any, c: Any, x: Any, y: Any) -> Any:
    """The tendency of the two-tier Lorenz-96."""
    model = Lorenz96t(params=L96TParams(F=F, h=h, b=b, c=c))
    return model.vector_field(0.0, L96TState(x=x, y=y))


def _divergence(tendency: Any, x: Any) -> Any:
    """∑ₖ ∂ẋₖ/∂xₖ, the rate at which a volume of states grows."""
    # not jax.jacfwd, whose split noether cannot read
    axes = jnp.eye(x.size)
    return sum(jax.jvp(tendency, (x,), (axes[k],))[1][k] for k in range(x.size))


L63 = ("sigma", "rho", "beta")


@claim(*L63, "x", "y", "z")
def products_of_lorenz63_do_no_work(sigma, rho, beta, x, y, z):
    """x·ẋ = (σ + r) x y − σ x² − y² − β z²: xz and xy only move energy."""
    rate = _lorenz63(sigma, rho, beta, x, y, z)
    work = x * rate.x + y * rate.y + z * rate.z
    return work - ((sigma + rho) * x * y - sigma * x**2 - y**2 - beta * z**2)


@claim(*L63, "x", "y", "z")
def lorenz63_contracts(sigma, rho, beta, x, y, z):
    """∇·ẋ = −(σ + 1 + β), the sum of the Lyapunov exponents."""

    def tendency(at: Any) -> Any:
        rate = _lorenz63(sigma, rho, beta, at[0], at[1], at[2])
        return jnp.stack([rate.x, rate.y, rate.z])

    return _divergence(tendency, jnp.stack([x, y, z])) + sigma + 1.0 + beta


@claim("sigma", "beta", "x", "a", "b", "c", positive=("beta",))
def lorenz63_rests_in_the_middle_of_a_wing(sigma, beta, x, a, b, c):
    """ẋ = 0 at x = y, z = r − 1 and x² = β (r − 1), with free weights."""
    rho = 1.0 + x**2 / beta
    rate = _lorenz63(sigma, rho, beta, x, x, rho - 1.0)
    return a * rate.x + b * rate.y + c * rate.z


@claim("F", shapes={"x": (5,)})
def advection_of_lorenz96_does_no_work(F, x):
    """x·ẋ = −|x|² + F ∑ x."""
    return jnp.sum(x * _lorenz96(F, x)) + jnp.sum(x**2) - F * jnp.sum(x)


@claim("F", shapes={"x": (5,)})
def lorenz96_contracts(F, x):
    """∇·ẋ = −5, minus the number of variables."""
    return _divergence(lambda at: _lorenz96(F, at), x) + 5.0


@claim("F", shapes={"a": (5,)})
def lorenz96_rests_at_its_forcing(F, a):
    """ẋ = 0 at xₖ = F, with free weights."""
    return jnp.sum(a * _lorenz96(F, F * jnp.ones(5)))


TIERS = {"x": (5,), "y": (10,)}


@claim("F", "h", "b", "c", shapes=TIERS, positive=("b",))
def coupling_of_the_tiers_does_no_work(F, h, b, c, x, y):
    """X·Ẋ + Y·Ẏ = −|X|² + F ∑ X − c |Y|²: the slow tier loses what the fast gains."""
    rate = _two_tier(F, h, b, c, x, y)
    work = jnp.sum(x * rate.x) + jnp.sum(y * rate.y)
    return work + jnp.sum(x**2) - F * jnp.sum(x) + c * jnp.sum(y**2)


@claim("h", "x", "y", false=True)
def tiers_exchange_no_energy(h, x, y):
    """False: with h ≠ 0, the work on X₁ is more than its own damping."""
    rate = _two_tier(0.0, h, 1.0, 1.0, x * jnp.ones(5), y * jnp.ones(10))
    return x * rate.x[0] + x**2
