"""The PV inversion of a layered model in a basin with coasts."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from gridax import CartesianCGrid2D, Mask2D
from gridax.solvers import CapacitanceSolver, build_capacitance_solver
from jaxtyping import Array, Bool, Float, Int


class CoastInversion(eqx.Module):
    """(∇² − λₘ) ψ̃ₘ = q̃ₘ for each vertical mode, with ψ̃ = 0 on every coast.

    The walls of the models are nodes of the grid, the corners of the cells, so the
    coast is the corners that touch a dry cell. ψ is zero there, on the mainland and
    on every island alike: no water crosses a coast, and none flows on balance between
    an island and the mainland, or between two islands.

    A capacitance matrix per mode corrects the solve on the rectangle, factorised
    once for the λₘ it is built with.

    Attributes:
        wet: One on the corners that touch no dry cell.
        solvers: The solver of each mode.
        lambdas: The λₘ the solvers are built for (1/m²).

    Examples:
        A basin with an island in the middle, and one mode:

        >>> import jax.numpy as jnp
        >>> import numpy as np
        >>> from gridax import CartesianCGrid2D, Mask2D
        >>> from sesmax_ocean._src.qg.coast import CoastInversion
        >>> grid = CartesianCGrid2D.from_interior(8, 8, 8.0, 8.0)
        >>> cells = np.pad(np.ones((8, 8), bool), 1)
        >>> cells[4:6, 4:6] = False
        >>> coast = CoastInversion.build(Mask2D.from_mask(cells), grid, [0.5])
        >>> psi = coast(-jnp.ones((1, *grid.shape)), jnp.array([0.5]))
        >>> bool(psi[0, 4, 4] == 0.0), bool(psi[0, 2, 2] > 0.0)
        (True, True)
    """

    wet: Float[Array, "y x"]
    solvers: tuple[CapacitanceSolver, ...]
    lambdas: Float[Array, " mode"]

    @classmethod
    def build(
        cls, mask: Mask2D, grid: CartesianCGrid2D, lambdas: Sequence[float]
    ) -> CoastInversion | None:
        """Factorise the inversion, or ``None`` if the only land is the outer walls."""
        wet = np.array(mask.wet(at="X", kind="strict")) > 0.5
        # the walls are the nodes 0 and N, whatever the ghost ring of the mask holds
        for edge in (0, -2, -1):
            wet[edge, :] = wet[:, edge] = False
        if wet[1:-2, 1:-2].all():
            return None
        dx, dy = grid.spacing("x"), grid.spacing("y")
        return cls(
            wet=jnp.asarray(wet, dtype=float),
            solvers=tuple(
                build_capacitance_solver(wet, dx, dy, float(lambda_))
                for lambda_ in lambdas
            ),
            lambdas=jnp.asarray(lambdas, dtype=float),
        )

    def __call__(
        self, q: Float[Array, "mode y x"], lambdas: Float[Array, " mode"]
    ) -> Float[Array, "mode y x"]:
        """ψ̃ of q̃, differentiable in both.

        Raises:
            RuntimeError: If ``lambdas`` are not those the solvers are built for.
        """
        # The factors are constants; the rule of `_solve` has the derivative in λ.
        frozen = jax.lax.stop_gradient(self)
        rtol = 1e3 * jnp.finfo(lambdas.dtype).eps
        q = eqx.error_if(
            q,
            jnp.any(jnp.abs(lambdas - frozen.lambdas) > rtol * frozen.lambdas),
            "the inversion with a coast is factorised for the Coriolis parameter and "
            "the stratification the model was created with; create it again",
        )
        return _solve(frozen.solvers, q, lambdas)


def through_the_coasts(
    field: Float[Array, "layer y x"],
    wet: Bool[Array, "y x"],
    axis: Literal["x", "y"],
) -> tuple[tuple[Float[Array, "layer y x"], ...], Bool[Array, "y x"]]:
    """``field`` continued from the water through its coasts, along one axis.

    Along a line of the grid the water comes in stretches, each between two coast
    nodes a and b. A field is odd about a free-slip coast, about its own value there:
    f(b + k) = 2 f(b) − f(b − k), and the same at a, as often as it takes. A flux
    should read the continuation of the stretch it is in, whatever lies behind the
    land, and the continuations of neighbours overlap. So there are two fields, for
    the even and for the odd stretches of each line, and a node outside the stretches
    of a field takes the continuation of the nearest one. The two axes differ behind
    a corner of the coast, so a flux takes the one it is normal to.

    A stencil in one stretch still reads another of the same field if the land and
    water between the two is narrower than twice what the stencil reads over a coast.

    Args:
        field: The field on the nodes. What it holds on land behind the coast nodes is
            not used.
        wet: The nodes that touch no dry cell. The first and the last of a line are dry.
        axis: The axis to continue along, ``"x"`` or ``"y"``.

    Returns:
        The two fields, equal to ``field`` on their own stretches and the coast nodes
        of those, and whether the face between a node and the next one along the axis
        is in an odd stretch.

    Examples:
        Water on the nodes 1 and 2, with the coast on the nodes 0 and 3:

        >>> import jax.numpy as jnp
        >>> from sesmax_ocean._src.qg.coast import through_the_coasts
        >>> wet = jnp.array([[False, True, True, False, False, False]])
        >>> field = jnp.array([[[0.0, 5.0, 2.0, 1.0, 9.0, 9.0]]])
        >>> (_, first), odd = through_the_coasts(field, wet, "x")
        >>> first[0, 0].tolist()
        [0.0, 5.0, 2.0, 1.0, 0.0, -3.0]
        >>> odd[0, :3].tolist()
        [True, True, True]
    """
    # a line along x is a row, and the layers come first in the field
    line = 0 if axis == "x" else 1
    fields, is_odd = jax.vmap(
        _continued_line, in_axes=(line + 1, line), out_axes=(line + 1, line)
    )(field, wet)
    # without the barrier XLA does this again for every node a stencil reads, which
    # makes the flux form of WENO 9 three times slower on a CPU
    return jax.lax.optimization_barrier(fields), is_odd


def _continued_line(
    field: Float[Array, "layer node"], wet: Bool[Array, " node"]
) -> tuple[tuple[Float[Array, "layer node"], ...], Bool[Array, " node"]]:
    """`through_the_coasts` of one line of the grid."""
    size = wet.size
    here = jnp.arange(size)
    is_first = wet & ~jnp.pad(wet, (1, 0))[:-1]
    is_last = wet & ~jnp.pad(wet, (0, 1))[1:]
    # the stretches of a line are 1, 2, …
    odd = jnp.cumsum(is_first) % 2 == 1

    def last(marked: Bool[Array, " node"]) -> Int[Array, " node"]:
        """The last marked node up to here, or −1."""
        return jax.lax.cummax(jnp.where(marked, here, -1))

    def following(marked: Bool[Array, " node"]) -> Int[Array, " node"]:
        """The first marked node from here on, or ``size``."""
        return jax.lax.cummin(jnp.where(marked, here, size), reverse=True)

    def continued(own: Bool[Array, " node"]) -> Float[Array, "layer node"]:
        # the coast nodes of the stretch before the node, or the one it is in, and of
        # the one after it
        start, end = last(own & is_first) - 1, last(own) + 1
        next_start, next_end = following(own) - 1, following(own & is_last) + 1
        is_before, is_after = end > 0, next_start < size - 1
        nearer = is_before & (~is_after | (here - end <= next_start - here)) & ~own
        exists = is_before | is_after
        # the coast nodes of the nearest stretch; any two nodes if there is none
        low = jnp.where(exists, jnp.where(nearer | own, start, next_start), 0)
        high = jnp.where(exists, jnp.where(nearer, end, next_end), 1)
        # how many whole stretches the node is beyond the start of this one
        folds, offset = jnp.divmod(here - low, high - low)
        is_mirrored = folds % 2 == 1
        first, final = field[:, low], field[:, high]
        inner = field[:, jnp.where(is_mirrored, high - offset, low + offset)]
        # f(b + k) = 2 f(b) − f(b − k), and f rises by 2 (f(b) − f(a)) in two stretches
        rise = (folds - is_mirrored) * (final - first)
        value = jnp.where(is_mirrored, 2.0 * final - inner, inner) + rise
        return jnp.where(exists, value, field)

    # the face after a node is in the stretch of the one of its two nodes that is wet
    is_odd = jnp.where(wet, odd, jnp.pad(odd, (0, 1))[1:])
    return (continued(wet & ~odd), continued(wet & odd)), is_odd


def _each_mode(
    solvers: tuple[CapacitanceSolver, ...], q: Float[Array, "mode y x"]
) -> Float[Array, "mode y x"]:
    modes = [solver(q[m]) for m, solver in enumerate(solvers)]
    return jnp.stack(modes).astype(q.dtype)


@eqx.filter_custom_jvp
def _solve(
    solvers: tuple[CapacitanceSolver, ...],
    q: Float[Array, "mode y x"],
    lambdas: Float[Array, " mode"],
) -> Float[Array, "mode y x"]:
    del lambdas
    return _each_mode(solvers, q)


@_solve.def_jvp
def _solve_jvp(primals: tuple, tangents: tuple) -> tuple:
    (solvers, q, lambdas), (_, dq, dlambdas) = primals, tangents
    psi = _solve(solvers, q, lambdas)
    # (∇² − λ) dψ = dq + ψ dλ
    source = jnp.zeros_like(q)
    if dq is not None:
        source = source + dq
    if dlambdas is not None:
        source = source + einx.multiply("mode, mode y x -> mode y x", dlambdas, psi)
    # the jvp of a linear map, which JAX can transpose where it cannot the map
    dpsi = jax.jvp(lambda q: _each_mode(solvers, q), (q,), (source,))[1]
    return psi, dpsi
