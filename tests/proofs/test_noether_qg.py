"""What the quasi-geostrophic models keep and lose, and which way they move.

ψ is free, in place of the solve for it, so a claim holds whichever q it belongs to.
In a closed basin of 4 x 4 cells, with 1 or 2 layers.
"""

from __future__ import annotations

from typing import Any

import pytest


pytest.importorskip("noether")

import jax.numpy as jnp

from sesmax_ocean.qg import BarotropicQGState

from ._qg import ONE, TWO, between_walls, reported, tendency_of, with_leaves
from ._scalars import claim
from ._toys import squared_slopes


ONE_LAYER = {"psi": (3, 3), "q": (3, 3)}
LAYERS = {"psi": (2, 3, 3), "q": (2, 3, 3)}
GRID = ("dx", "dy")


@claim(*GRID, "beta", shapes=ONE_LAYER, positive=GRID)
def advection_keeps_the_energy(dx, dy, beta, psi, q):
    """∑ ψ ∂ₜq = 0, which is minus the rate of ½ ∑ |∇ψ|² = −½ ∑ ψ q, with β."""
    return jnp.sum(psi * tendency_of(with_leaves(ONE, dx, dy, beta=beta), psi, q))


@claim(*GRID, shapes=ONE_LAYER, positive=GRID)
def advection_keeps_the_enstrophy(dx, dy, psi, q):
    """∑ q ∂ₜq = 0 without β."""
    return jnp.sum(q * tendency_of(with_leaves(ONE, dx, dy), psi, q))


@claim(*GRID, "beta", shapes=LAYERS | {"w": (2,)}, positive=GRID)
def advection_keeps_the_energy_of_each_layer(dx, dy, beta, psi, q, w):
    """∑ ψₖ ∂ₜqₖ = 0 in each layer, so H₁ and H₂ may weigh them."""
    rate = tendency_of(with_leaves(TWO, dx, dy, beta=beta), psi, q)
    return jnp.sum(w * jnp.sum(psi * rate, axis=(1, 2)))


@claim(*GRID, "beta", shapes={"psi": (3,), "w": (3,)}, positive=GRID)
def planetary_vorticity_goes_west(dx, dy, beta, psi, w):
    """∂ₜq = −β ∂ₓψ from rest, where ψ is the same in y, so that ψ moves west."""
    model = with_leaves(ONE, dx, dy, beta=beta)
    wave = psi[None, :] * jnp.ones((3, 1))
    rate = tendency_of(model, wave, 0.0 * wave)[1]
    around = jnp.pad(psi, 1)
    return jnp.sum(w * (rate + beta * (around[2:] - around[:-2]) / (2.0 * dx)))


@claim(*GRID, "speed", "slope", positive=GRID)
def flow_carries_the_vorticity(dx, dy, speed, slope):
    """∂ₜq = −U ∂ₓq with ψ = −U y and q = s x, away from the walls."""
    model = with_leaves(ONE, dx, dy)
    along = (jnp.arange(3.0) - 1.0)[:, None] * jnp.ones((1, 3))
    rate = tendency_of(model, -speed * dy * along, slope * dx * along.T)
    return rate[1, 1] + speed * slope


@claim(*GRID, "kappa", shapes=ONE_LAYER, positive=GRID)
def bottom_drag_takes_the_energy_of_the_flow(dx, dy, kappa, psi, q):
    """d(½ ∑ |∇ψ|²)/dt = −∑ ψ ∂ₜq = −κ ∑ |∇ψ|², the walls included."""
    rate = tendency_of(with_leaves(ONE, dx, dy, kappa=kappa), psi, q)
    return kappa * squared_slopes(between_walls(psi), dx, dy) - jnp.sum(psi * rate)


@claim(*GRID, "nu", shapes=ONE_LAYER, positive=GRID)
def lateral_viscosity_takes_enstrophy(dx, dy, nu, psi, q):
    """d(½ ∑ q²)/dt = −ν ∑ |∇q|², the walls included."""
    rate = tendency_of(with_leaves(ONE, dx, dy, nu=nu), psi, q)
    return nu * squared_slopes(between_walls(q), dx, dy) + jnp.sum(q * rate)


FRICTION = ("kappa", "nu")


@claim(
    *(*GRID, "beta", *FRICTION, "tau"),
    shapes=LAYERS | {"H": (2,), "w": (2,)},
    positive=(*GRID, "H"),
)
def layers_are_driven_at_the_top_and_dragged_at_the_bottom(
    dx, dy, beta, kappa, nu, tau, psi, q, H, w
):
    """Each layer moves as one alone, but for τ / H₁ on the first and κ on the last.

    At one corner of the basin.
    """
    both = tendency_of(
        with_leaves(TWO, dx, dy, beta=beta, kappa=kappa, nu=nu, tau=tau, H=H), psi, q
    )
    shared = {"beta": beta, "nu": nu}
    top = with_leaves(ONE, dx, dy, tau=tau / H[0], **shared)
    bottom = with_leaves(ONE, dx, dy, kappa=kappa, **shared)
    off = both[0] - tendency_of(top, psi[0], q[0])
    under = both[1] - tendency_of(bottom, psi[1], q[1])
    return w[0] * off[0, 0] + w[1] * under[0, 0]


@claim(*GRID, "tau", positive=GRID)
def wind_spins_the_basin_up(dx, dy, tau):
    """∂ₜq = +τ F from rest, with a uniform F = 1."""
    rest = jnp.zeros((3, 3))
    return tendency_of(with_leaves(ONE, dx, dy, tau=tau), rest, rest)[1, 1] - tau


@claim(shapes={"q": (6, 6), "w": (4, 6)})
def walls_hold_no_vorticity(q, w):
    """The boundary conditions put q = 0 on the four walls, whatever it was."""
    held = ONE.apply_boundary_conditions(BarotropicQGState(potential_vorticity=q))
    q = held.potential_vorticity
    return jnp.sum(w * jnp.stack([q[0], q[-2], q[:, 0], q[:, -2]]))


UNITS = ("length", "time")


@claim(
    *(*UNITS, *GRID, "beta", *FRICTION, "tau"),
    shapes=ONE_LAYER,
    positive=(*UNITS, *GRID),
)
def units_of_the_vorticity_equation(length, time, dx, dy, beta, kappa, nu, tau, psi, q):
    """∂ₜq is 1 / T², for β in 1 / (L T), κ in 1 / T, ν in L² / T and τ in 1 / T².

    At one corner of the basin.
    """

    def rate(length: Any, time: Any) -> Any:
        model = with_leaves(
            ONE,
            length * dx,
            length * dy,
            beta=beta / (length * time),
            kappa=kappa / time,
            nu=nu * length**2 / time,
            tau=tau / time**2,
        )
        return tendency_of(model, psi * length**2 / time, q / time)[0, 0]

    return rate(length, time) - rate(1.0, 1.0) / time**2


@claim(*UNITS, *GRID, "a", shapes=ONE_LAYER, positive=(*UNITS, *GRID))
def units_of_the_reported_energy_and_enstrophy(length, time, dx, dy, a, psi, q):
    """∫ ½ |u|² dA is L⁴ / T² and ∫ ½ q² dA is L² / T²."""
    other = with_leaves(ONE, length * dx, length * dy)
    ones = reported(with_leaves(ONE, dx, dy), psi, q)
    rescaled = reported(other, psi * length**2 / time, q / time)
    energy = rescaled.kinetic_energy - ones.kinetic_energy * length**4 / time**2
    enstrophy = rescaled.enstrophy - ones.enstrophy * length**2 / time**2
    return energy + a * enstrophy


@claim(*GRID, "a", shapes=LAYERS, positive=GRID)
def reported_energy_and_enstrophy_are_those_of_the_flow(dx, dy, a, psi, q):
    """½ ∑ |∇ψₖ|² ΔA over all the faces, the walls included, and ½ ∑ qₖ² ΔA."""
    report = reported(with_leaves(TWO, dx, dy), psi, q)
    slopes = sum(squared_slopes(between_walls(psi[k]), dx, dy) for k in range(2))
    energy = report.total_kinetic_energy - 0.5 * slopes * dx * dy
    enstrophy = report.total_enstrophy - 0.5 * jnp.sum(q**2) * dx * dy
    return energy + a * enstrophy


@claim(*GRID, shapes={"psi": (3, 3)}, positive=GRID)
def reported_energy_is_the_one_that_advection_keeps(dx, dy, psi):
    """The kinetic energy is −½ ∑ ψ q ΔA, with the q = ∇²ψ that ψ solves for."""
    model = with_leaves(ONE, dx, dy)
    q = model.ops.laplacian(between_walls(psi))[1:-2, 1:-2]
    report = reported(model, psi, q)
    return report.kinetic_energy + 0.5 * jnp.sum(psi * q) * dx * dy


@claim("beta", "p", false=True)
def advection_keeps_the_enstrophy_with_beta(beta, p):
    """False: β trades the enstrophy of q with that of βy."""
    ones = jnp.zeros((3, 3)).at[1, 1].set(1.0)
    rate = tendency_of(with_leaves(ONE, beta=beta), p * ones, jnp.roll(ones, 1, axis=1))
    return jnp.sum(jnp.roll(ones, 1, axis=1) * rate)
