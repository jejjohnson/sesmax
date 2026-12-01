"""The old operators' calls, written with the terms that replaced them (sesmax#262).

``LinearDrag2D(grid, mask)(u, v, r)`` and its relatives took the fields as
arguments and returned the tendencies. Their tests moved here with the same
inputs and the same expected numbers, and call the new terms through these
adapters: each builds a state from the arrays, calls the term and returns
the tendencies of the named fields in the old order.
"""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array

from sesmax_param.parameterizations import LinearDrag, QuadraticDrag, RayleighRelaxation


class Flow(eqx.Module):
    """A velocity ``(u, v)``."""

    u: Array
    v: Array


class ThickFlow(eqx.Module):
    """A velocity ``(u, v)`` and the layer thickness ``h`` of a quadratic drag."""

    u: Array
    v: Array
    h: Array


class Tracer(eqx.Module):
    """One field ``q``."""

    q: Array


def linear_drag(grid=None, mask=None):
    """``(u, v, r) -> (du, dv)``, as ``LinearDrag2D`` and ``LinearDrag3D``."""

    def call(u, v, r):
        out = LinearDrag(coefficient=r, grid=grid, mask=mask)(0.0, Flow(u=u, v=v))
        return out.u, out.v

    return call


def quadratic_drag(grid=None, mask=None):
    """``(u, v, cd, h_bot) -> (du, dv)``, as ``QuadraticDrag2D`` and ``3D``.

    A number ``h_bot`` is the term's constant thickness, and an array is the
    state's thickness field.
    """

    def call(u, v, cd, h_bot):
        if isinstance(h_bot, int | float):
            term = QuadraticDrag(coefficient=cd, thickness=h_bot, grid=grid, mask=mask)
            out = term(0.0, Flow(u=u, v=v))
        else:
            term = QuadraticDrag(coefficient=cd, thickness="h", grid=grid, mask=mask)
            out = term(0.0, ThickFlow(u=u, v=v, h=h_bot))
        return out.u, out.v

    return call


def rayleigh(grid=None, mask=None):
    """``(q, r, q_ref=None) -> dq``, as ``RayleighDamping2D`` and ``3D``."""

    def call(q, r, q_ref=None):
        term = RayleighRelaxation(
            coefficient=r, fields=("q",), reference=q_ref, grid=grid, mask=mask
        )
        return term(0.0, Tracer(q=q)).q

    return call


def linear_drag_tendency(vel, r):
    """``-r vel``, as ``linear_drag_tendency``: a pointwise ``LinearDrag``."""
    return LinearDrag(coefficient=r, fields=("q",))(0.0, Tracer(q=vel)).q


def quadratic_drag_tendency(vel, speed, cd, h_bot):
    """``-cd speed vel / h_bot``, as ``quadratic_drag_tendency``.

    A pointwise ``QuadraticDrag`` reads the speed from the velocity, so the
    cross component is the one that gives ``speed``.
    """
    cross = jnp.sqrt(speed**2 - vel**2)
    term = QuadraticDrag(coefficient=cd, thickness="h")
    return term(0.0, ThickFlow(u=vel, v=cross, h=jnp.asarray(h_bot))).u


def rayleigh_tendency(q, r, q_ref=None):
    """``-r (q - q_ref)``, as ``rayleigh_tendency``: a pointwise relaxation."""
    term = RayleighRelaxation(coefficient=r, fields=("q",), reference=q_ref)
    return term(0.0, Tracer(q=q)).q


def layer_drag(u, v, *, coef, layer=-1):
    """``(du, dv)``, as ``linear_drag``: one layer dragged by a profile of rates."""
    if u.ndim >= 3:
        coef = coef * jnp.zeros(u.shape[-3]).at[layer].set(1.0)[:, None, None]
    out = LinearDrag(coefficient=coef)(0.0, Flow(u=u, v=v))
    return out.u, out.v


def sponge(x, x_ref, *, coef, weight):
    """``-coef W (x - x_ref)``, as ``rayleigh_relaxation``: a field of rates."""
    term = RayleighRelaxation(coefficient=coef * weight, fields=("q",), reference=x_ref)
    return term(0.0, Tracer(q=x)).q
