"""The layers of the quasi-geostrophic models: their modes, and the balanced state.

With 2 layers, in a closed basin of 4 x 4 cells. The matrix of the modes and the
pressure are free, in place of the eigenvectors and of the solve.
"""

from __future__ import annotations

from typing import Any
from unittest import mock

import pytest


pytest.importorskip("noether")

import equinox as eqx
import gridax
import jax.numpy as jnp

from sesmax_core.vertical import build_coupling_matrix
from sesmax_ocean._src.qg import baroclinic, reparameterized
from sesmax_ocean.qg import ReparameterizedQG
from sesmax_ocean.swm import MultilayerSW2DState

from . import _models, _qg
from ._scalars import claim


GRID = ("dx", "dy")
ENTRIES = ("a", "b", "c", "e")


def _with_modes(modal: Any, to_modes: Any, to_layers: Any, eigenvalues: Any) -> Any:
    """The transform with these matrices."""
    return eqx.tree_at(
        lambda m: (m.Cl2m, m.Cm2l, m.eigenvalues),
        modal,
        (to_modes, to_layers, eigenvalues),
    )


def _mode_residual(
    module: Any, solve: Any, ops: Any, f: Any, modes: Any, values: Any, psi: Any
) -> Any:
    """What a solve for the PV ∇²ψ − f² A ψ asks of each mode, and what it gives back.

    ``solve(modal, q)`` is the model's, and ``module`` is where it finds
    ``pv_inversion``. A = C⁻¹ diag(λ) C, for any λ and any C = L U.
    """
    a, b, c, e = modes
    # C = [[1, 0], [c, 1]] [[a, b], [0, e]], whose inverse needs only a and e
    to_modes = jnp.stack([jnp.stack([a, b]), jnp.stack([c * a, c * b + e])])
    to_layers = jnp.stack(
        [jnp.stack([(c * b + e) / (a * e), -b / (a * e)]), jnp.stack([-c / e, 1.0 / e])]
    )
    modal = _with_modes(_qg.TWO.modal, to_modes, to_layers, values)
    psi = _qg.between_walls(psi)
    solved = jnp.tensordot(to_modes, psi, axes=1)
    stretched = jnp.tensordot(to_layers, values[:, None, None] * solved, axes=1)
    asked = []

    def pv_inversion(rhs: Any, dx: Any, dy: Any, *, lambda_: Any, bc: str) -> Any:
        assert bc == "dst"
        across = (solved[:, 2, 3] - 2.0 * solved[:, 2, 2] + solved[:, 2, 1]) / dx**2
        along = (solved[:, 3, 2] - 2.0 * solved[:, 2, 2] + solved[:, 1, 2]) / dy**2
        asked.append(across + along - lambda_ * solved[:, 2, 2] - rhs[:, 2, 2])
        return solved

    with mock.patch.object(module, "pv_inversion", pv_inversion):
        back = solve(modal, ops.laplacian(psi) - f**2 * stretched)
    return asked[0] + (back - psi)[:, 2, 2]


MODES = {"values": (2,), "psi": (2, 3, 3), "w": (2,)}


@claim(*(*GRID, "f", *ENTRIES), shapes=MODES, positive=GRID)
def modes_solve_the_layers(dx, dy, f, a, b, c, e, values, psi, w):
    """The solve of ``BaroclinicQG`` is (∇² − f² λₘ) ψ̃ₘ = q̃ₘ in each mode."""
    model = _qg.with_leaves(_qg.TWO, dx, dy)

    def solve(modal: Any, q: Any) -> Any:
        where = lambda m: (m.modal, m.consts.coriolis_parameter)
        return eqx.tree_at(where, model, (modal, f))._invert_pv(q)

    modes = (a, b, c, e)
    return jnp.sum(
        w * _mode_residual(baroclinic, solve, model.ops, f, modes, values, psi)
    )


@claim(*(*GRID, "f", *ENTRIES), shapes=MODES, positive=GRID)
def modes_solve_the_projection(dx, dy, f, a, b, c, e, values, psi, w):
    """The same for the pressure that ``ReparameterizedQG`` projects with."""
    swm = _models.with_leaves(_qg.PROJECTED.swm, dx, dy, f=f)

    def solve(modal: Any, q: Any) -> Any:
        with_modes = eqx.tree_at(lambda m: m.modal, swm, modal)
        model = eqx.tree_at(lambda m: m.swm, _qg.PROJECTED, with_modes)
        return model._solve_helmholtz(q)

    modes = (a, b, c, e)
    return jnp.sum(
        w * _mode_residual(reparameterized, solve, swm.ops, f, modes, values, psi)
    )


def _balanced(dx: Any, dy: Any, f: Any, H: Any, g: Any, pressure: Any) -> Any:
    """The model, and the state that it projects on where the solve gives a pressure.

    Its coupling matrix is split as diag(1/H) Dᵀ diag(1/g) D, with D the difference
    over an interface, which is not the split into modes but has its three parts.
    """
    swm = _models.with_leaves(_qg.PROJECTED.swm, dx, dy, g=g, H=H, f=f, beta=0.0)
    over = jnp.asarray([[1.0, 0.0], [-1.0, 1.0]])
    modal = _with_modes(swm.modal, over, over.T / H[:, None], 1.0 / g)
    model = eqx.tree_at(
        lambda m: m.swm, _qg.PROJECTED, eqx.tree_at(lambda m: m.modal, swm, modal)
    )
    rest = jnp.zeros_like(pressure)
    state = MultilayerSW2DState(rest, rest, rest)
    with mock.patch.object(ReparameterizedQG, "_solve_helmholtz", lambda *_: pressure):
        return model, model.project(state)


STRATIFIED = {"H": (2,), "g": (2,), "p": (2, 3, 3), "w": (2,)}


@claim(*GRID, "f", shapes=STRATIFIED, positive=(*GRID, "H", "g"))
def thickness_balances_the_pressure(dx, dy, f, H, g, p, w):
    """The projected thicknesses push the flow with −f ∂ₓp in each layer.

    The coupling matrix of the QG models is the inverse of the pressure that the
    layered shallow water sums over the interfaces. The thickness is at the centres,
    so it balances the mean of the pressure over the corners of a cell.
    """
    pressure = _qg.between_walls(p)
    model, state = _balanced(dx, dy, f, H, g, pressure)
    rest = jnp.zeros_like(pressure)
    still = MultilayerSW2DState(state.thickness, rest, rest)
    push = model.swm.dynamics(0.0, still).zonal_velocity[:, 2, 1]
    at_centres = gridax.avg_xbwd_ybwd_2d(pressure)
    slope = (at_centres[:, 1, 1] - at_centres[:, 1, 0]) / dx
    return jnp.sum(w * (push + f * slope))


@claim(*GRID, "f", shapes=STRATIFIED, positive=(*GRID, "H", "g"))
def geostrophic_flow_does_not_diverge(dx, dy, f, H, g, p, w):
    """∂ₓu_g + ∂ᵧv_g = 0 in each layer, away from the walls."""
    model, state = _balanced(dx, dy, f, H, g, _qg.between_walls(p))
    flow = state.zonal_velocity, state.meridional_velocity
    return jnp.sum(w * model.ops.divergence(*flow)[:, 2, 2])


@claim(*GRID, "f", shapes={"p": (2, 3, 3), "w": (2, 2)}, positive=GRID)
def geostrophic_flow_has_the_vorticity_that_the_solve_inverts(dx, dy, f, p, w):
    """∂ₓv_g − ∂ᵧu_g is the five-point ∇²p, in the middle and in a basin corner."""
    pressure = _qg.between_walls(p)
    ones = jnp.ones(2)
    model, state = _balanced(dx, dy, f, ones, ones, pressure)
    curl = model.ops.curl(state.zonal_velocity, state.meridional_velocity)
    error = curl - model.ops.laplacian(pressure, at="X")
    return jnp.sum(w[0] * error[:, 2, 2] + w[1] * error[:, 1, 1])


@claim(shapes={"H": (2,), "g": (2,), "w": (2, 2)}, positive=("H", "g"))
def coupling_matrix_is_the_split_one(H, g, w):
    """``build_coupling_matrix`` is the matrix that ``_balanced`` splits."""
    over = jnp.asarray([[1.0, 0.0], [-1.0, 1.0]])
    split = (over.T / H[:, None]) @ (over / g[:, None])
    return jnp.sum(w * (build_coupling_matrix(H, g) - split))


@claim(*GRID, "f", "s", "r", "a", "b", positive=GRID)
def geostrophic_flow_follows_the_pressure(dx, dy, f, s, r, a, b):
    """u_g = −∂ᵧp and v_g = ∂ₓp in the top layer, for p = s x + r y."""
    steps = jnp.arange(3.0) - 1.0
    plane = s * dx * steps[None, :] + r * dy * steps[:, None]
    pressure = _qg.between_walls(jnp.stack([plane, 0.0 * plane]))
    ones = jnp.ones(2)
    _, state = _balanced(dx, dy, f, ones, ones, pressure)
    along_x = state.zonal_velocity[0, 2, 2]
    return a * (along_x + r) + b * (state.meridional_velocity[0, 2, 2] - s)


FLOW = {"H": (2,), "h": (2, 6, 6), "u": (2, 6, 6), "v": (2, 6, 6), "w": (2,)}


@claim(*GRID, "f", shapes=FLOW, positive=(*GRID, "H"))
def projection_inverts_the_vorticity(dx, dy, f, H, h, u, v, w):
    """q = ∂ₓv − ∂ᵧu − f (h̄ − H) / H at a corner, with h̄ the mean of its four cells."""
    swm = _models.with_leaves(_qg.PROJECTED.swm, dx, dy, f=f, H=H)
    model = eqx.tree_at(lambda m: m.swm, _qg.PROJECTED, swm)
    q = model._potential_vorticity(MultilayerSW2DState(h, u, v))[:, 2, 2]
    curl = (v[:, 2, 3] - v[:, 2, 2]) / dx - (u[:, 3, 2] - u[:, 2, 2]) / dy
    return jnp.sum(w * (q - curl + f * (gridax.avg_xfwd_yfwd_2d(h)[:, 1, 1] - H) / H))


@claim("f", "p", false=True)
def top_layer_does_not_feel_its_pressure(f, p):
    """False: a pressure in the top layer changes its thickness."""
    pressure = jnp.zeros((2, 6, 6)).at[0, 2, 2].set(p)
    ones = jnp.ones(2)
    _, state = _balanced(1.0, 1.0, f, ones, ones, pressure)
    return state.thickness[0, 2, 2] - 1.0
