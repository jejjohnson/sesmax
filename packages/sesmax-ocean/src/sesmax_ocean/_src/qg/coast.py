"""The PV inversion of a layered model in a basin with coasts, and its waters."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from gridax import CartesianCGrid2D, Mask2D
from gridax.solvers import CapacitanceSolver, build_capacitance_solver
from jaxtyping import Array, Float, Int
from scipy import ndimage


class Waters(eqx.Module):
    """The pieces of water that land cuts apart, each of which keeps its own volume.

    Two wet cells that share an edge or a corner are in one piece, so a node touches the
    water of one piece at most.

    Attributes:
        area: The share of the four cells around each node that is water. It is one on
            the free nodes, and the weight of the trapezoidal rule everywhere.
        piece: The piece that each node touches, and any piece for a node that touches
            none.
        shore: The row and the column of one node on the walls or coasts of each piece.

    Examples:
        A strip of land across a basin of 6 x 4 cells:

        >>> import numpy as np
        >>> from sesmax_ocean._src.qg.coast import Waters
        >>> cells = np.pad(np.ones((4, 6), bool), 1)
        >>> cells[:, 3] = False
        >>> waters = Waters.of(cells)
        >>> waters.piece[1].tolist(), waters.area[1].tolist()
        ([0, 0, 0, 1, 1, 1, 1, 1], [0.5, 1.0, 0.5, 0.5, 1.0, 1.0, 0.5, 0.0])
    """

    area: Float[Array, "y x"]
    piece: Int[Array, "y x"]
    shore: Int[Array, "piece 2"]

    @classmethod
    def of(cls, wet: np.ndarray) -> Waters:
        """The waters of the wet cells of a grid, whose ring of ghosts is land."""
        # the ring of ghosts lies outside the walls
        wet = np.pad(np.asarray(wet, dtype=bool)[1:-1, 1:-1], 1)
        labels, count = ndimage.label(wet, structure=np.ones((3, 3)))
        # node (j, i) is the north-eastern corner of cell (j, i)
        around = np.pad(labels, ((0, 1), (0, 1)))
        corners = [around[:-1, :-1], around[1:, :-1], around[:-1, 1:], around[1:, 1:]]
        piece = np.maximum.reduce(corners)
        area = sum(corner > 0 for corner in corners) / 4.0
        on_shore = (area > 0.0) & (area < 1.0)
        shore = [
            np.argwhere(on_shore & (piece == label))[:1]
            for label in range(1, count + 1)
        ]
        # the ghosts behind the northern and eastern walls go with the walls
        piece = np.pad(piece[:-1, :-1], ((0, 1), (0, 1)), mode="edge")
        return cls(
            area=jnp.asarray(area, dtype=float),
            piece=jnp.asarray(np.maximum(piece - 1, 0)),
            shore=jnp.asarray(np.concatenate(shore), dtype=int),
        )

    def integral(self, field: Float[Array, "mode y x"]) -> Float[Array, "mode piece"]:
        """∫ dA of a field over each piece, in cells."""
        totals = jnp.zeros((field.shape[0], self.shore.shape[0]), dtype=field.dtype)
        return totals.at[:, self.piece].add(field * self.area.astype(field.dtype))

    def everywhere(
        self, numbers: Float[Array, "mode piece"]
    ) -> Float[Array, "mode y x"]:
        """The number of its piece at each node."""
        return numbers[:, self.piece]

    def on_the_shore(self, field: Float[Array, "mode y x"]) -> Float[Array, "mode y x"]:
        """At each node, the value of ``field`` on the walls and coasts of its piece."""
        return self.everywhere(field[:, self.shore[:, 0], self.shore[:, 1]])


class WallSolution(eqx.Module):
    """hₘ of each vertical mode: (∇² − f₀² λₘ) hₘ = 0, with hₘ = 1 on the walls.

    It changes with f₀² λₘ alone, so the model keeps the one it was created with and
    solves again only if those change.

    Attributes:
        values: hₘ.
        lambdas: The f₀² λₘ it is for (1/m²).

    Examples:
        It is one on the walls, and falls to zero over a deformation radius:

        >>> from sesmax_ocean.qg import BaroclinicQG
        >>> walls = BaroclinicQG.create(nx=64, ny=64).walls
        >>> float(walls.values[-1, 0, 32]), bool(walls.values[-1, 32, 32] < 1e-3)
        (1.0, True)
    """

    values: Float[Array, "mode ..."]
    lambdas: Float[Array, " mode"]


def solve_walls(model: Any, lambdas: Float[Array, " mode"]) -> Float[Array, "mode ..."]:
    """hₘ for ``lambdas``, from the solve of ``model`` with zero on the walls.

    Examples:
        The solve that a model does when it is created:

        >>> from sesmax_ocean._src.qg.coast import solve_walls
        >>> from sesmax_ocean.qg import BaroclinicQG
        >>> model = BaroclinicQG.create(nx=16, ny=16)
        >>> values = solve_walls(model, model.walls.lambdas)
        >>> bool(abs(values - model.walls.values).max() < 1e-5)
        True
    """
    # hₘ − 1 is zero on the walls, and (∇² − f₀² λₘ) (hₘ − 1) = f₀² λₘ
    source = einx.multiply(
        "mode, ... -> mode ...", lambdas, jnp.ones_like(model.y_offset)
    )
    return 1.0 + model._solve_modes(source, lambdas)


@eqx.filter_custom_jvp
def wall_solution(
    model: Any, lambdas: Float[Array, " mode"]
) -> Float[Array, "mode ..."]:
    """hₘ for ``lambdas``: the one that ``model`` keeps, if it is for them.

    Examples:
        A shorter deformation radius holds the solution closer to the walls:

        >>> from sesmax_ocean._src.qg.coast import wall_solution
        >>> from sesmax_ocean.qg import BaroclinicQG
        >>> model = BaroclinicQG.create(nx=16, ny=16)
        >>> closer = wall_solution(model, 4.0 * model.walls.lambdas)
        >>> bool(closer[-1, 1, 8] < model.walls.values[-1, 1, 8])
        True
    """
    walls = model.walls
    return jax.lax.cond(
        jnp.all(lambdas == walls.lambdas),
        lambda: walls.values.astype(lambdas.dtype),
        lambda: solve_walls(model, lambdas).astype(lambdas.dtype),
    )


@wall_solution.def_jvp
def _wall_solution_jvp(primals: tuple, tangents: tuple) -> tuple:
    (model, lambdas), (_, dlambdas) = primals, tangents
    homogeneous = wall_solution(model, lambdas)
    if dlambdas is None:
        return homogeneous, jnp.zeros_like(homogeneous)
    # (∇² − λ) dh = h dλ, zero on the walls
    source = einx.multiply("mode, mode ... -> mode ...", dlambdas, homogeneous)

    def solve(source: Float[Array, "mode ..."]) -> Float[Array, "mode ..."]:
        return model._solve_modes(source, lambdas)

    # the jvp of a linear map, which JAX can transpose where it cannot the map
    zero = jnp.zeros_like(source)
    return homogeneous, jax.jvp(solve, (zero,), (source,))[1]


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
