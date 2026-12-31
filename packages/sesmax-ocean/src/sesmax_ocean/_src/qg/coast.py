"""The PV inversion of a layered model in a basin with coasts, and its waters."""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from typing import Any, Literal

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from gaussx_linalg import EigenDecomposition, kronecker_sum_solve
from gridax import BC, CartesianCGrid2D, Dirichlet, Mask2D, fill_ghosts
from gridax.solvers import (
    CapacitanceSolver,
    MultigridSolver,
    build_capacitance_solver,
)
from jaxtyping import Array, ArrayLike, Bool, Float, Int
from scipy import ndimage
from spectraldiffx import dst, dst1_eigenvalues

from sesmax_core import ModalTransform
from sesmax_core.fields import each
from sesmax_ocean._src.errors import ConfigurationError


#: ψ is constant on the wall corners, and the vorticity there is zero.
WALLS = BC(x=Dirichlet(0.0), y=Dirichlet(0.0))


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

    @property
    def free(self) -> Bool[Array, "y x"]:
        """The nodes of water, off the walls, the coasts and the land."""
        return self.area == 1.0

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
        >>> from gridax import BC, CartesianCGrid2D, Dirichlet, Mask2D, fill_ghosts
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

    @classmethod
    def of_modes(
        cls,
        mask: Mask2D | None,
        grid: CartesianCGrid2D,
        modal: ModalTransform,
        coriolis_parameter: float,
        poisson_bc: str,
    ) -> CoastInversion | None:
        """The inversion of the modes of a layered model, with λₘ times f₀².

        Raises:
            ConfigurationError: If there is land and ``poisson_bc`` is not ``"dst"``.
        """
        if mask is None:
            return None
        # f₀² λₘ
        lambdas = jnp.asarray(coriolis_parameter) ** 2 * modal.eigenvalues
        coast = cls.build(mask, grid, lambdas)
        if coast is not None and poisson_bc != "dst":
            raise ConfigurationError(
                f"a mask with land needs poisson_bc='dst', not {poisson_bc!r}"
            )
        return coast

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


class SineInversion(eqx.Module):
    """(∇² − λₘ) ψ̃ₘ = q̃ₘ with ψ̃ = 0 on the walls, by products with matrices of sines.

        ψ̃ₘ = S_y [ (S_y q̃ₘ S_x) / (e_y ⊕ e_x − λₘ) ] S_x

    S is the orthonormal sine transform (DST-I), its own inverse, and e the eigenvalues
    of the second difference. It is the solve of ``pv_inversion`` to rounding, which
    takes the transforms by FFT. On one core the products take about two thirds of its
    time on a box of a hundred nodes a side, and as long as the FFT on one of 250. Their
    cost grows as the cube of the side, so the FFT wins on a larger grid.

    Attributes:
        rows: S_y and e_y (1/m²), on the nodes between the walls.
        columns: S_x and e_x.

    Examples:
        >>> import jax.numpy as jnp
        >>> from gridax import CartesianCGrid2D
        >>> from sesmax_core.gfd import pv_inversion
        >>> from sesmax_ocean._src.qg.coast import SineInversion
        >>> grid = CartesianCGrid2D.from_interior(8, 6, 8.0, 6.0)
        >>> q = jnp.zeros((1, *grid.shape)).at[0, 3, 4].set(1.0)
        >>> lambdas = jnp.array([0.5])
        >>> by_fft = pv_inversion(q, 1.0, 1.0, lambda_=lambdas, bc="dst")
        >>> by_matrix = SineInversion.on(grid)(q, lambdas)
        >>> bool(jnp.allclose(by_matrix, by_fft, atol=1e-6))
        True
    """

    rows: EigenDecomposition
    columns: EigenDecomposition

    @classmethod
    def on(cls, grid: CartesianCGrid2D) -> SineInversion:
        """The inversion on the nodes of a grid, whose walls are the nodes 0 and N."""

        def difference(size: int, spacing: float) -> EigenDecomposition:
            units = jnp.eye(size)
            sines = jax.vmap(lambda unit: dst(unit, type=1, norm="ortho"))(units)
            # S is its own inverse
            return EigenDecomposition(dst1_eigenvalues(size, spacing), sines, sines)

        # the walls and the ghost behind the far one hold no unknown
        rows, columns = (size - 3 for size in grid.shape)
        return cls(
            rows=difference(rows, grid.spacing("y")),
            columns=difference(columns, grid.spacing("x")),
        )

    def __call__(
        self, q: Float[Array, "mode y x"], lambdas: Float[Array, " mode"]
    ) -> Float[Array, "mode y x"]:
        """ψ̃ of q̃, zero on the walls and the ghosts."""
        # the matrices depend on the shape of the grid alone
        fixed = jax.lax.stop_gradient(self)
        factors = jax.tree.map(
            lambda leaf: leaf.astype(q.dtype), (fixed.rows, fixed.columns)
        )
        inside = jax.vmap(partial(kronecker_sum_solve, factors))(
            q[..., 1:-2, 1:-2], lambdas.astype(q.dtype)
        )
        return jnp.zeros_like(q).at[..., 1:-2, 1:-2].set(inside)


def hold_walls(q: Any, grid: CartesianCGrid2D, coast: CoastInversion | None) -> Any:
    """Zero on the wall corners and the coasts, and odd about the walls on the ring.

    ψ is constant on the same corners, so q is the vorticity at the corners; a ring of
    zeros, as for a field of cells, would leave the northern and eastern walls free.

    Examples:
        >>> import jax.numpy as jnp
        >>> from gridax import CartesianCGrid2D
        >>> from sesmax_ocean._src.qg.coast import hold_walls
        >>> grid = CartesianCGrid2D.from_interior(4, 4, 4.0, 4.0)
        >>> hold_walls(jnp.ones(grid.shape), grid, None)[2].tolist()
        [0.0, 1.0, 1.0, 1.0, 0.0, -1.0]
    """
    if coast is not None:
        q = each(lambda array: array * coast.wet.astype(array.dtype), q)
    return each(lambda array: fill_ghosts(array, grid, WALLS, stagger="X"), q)


def coast_vorticity(
    streamfunction: Float[Array, "layer y x"],
    grid: CartesianCGrid2D,
    waters: Waters,
    slip: Float[ArrayLike, ""],
) -> Float[Array, "layer y x"]:
    """The vorticity that friction along the coast makes on its nodes, 0 elsewhere.

    With ψ₀ on the coast and ψ₁ one node offshore, a distance d away, the current
    beside the coast is (ψ₁ − ψ₀) / d. A coast that lets the share ``slip`` of it
    through has

        ζ = 2 (1 − slip) (ψ₁ − ψ₀) / d²,

    which is Thom's formula at no slip and zero at free slip. A corner that sticks out
    into the water has a node offshore on two sides, and takes half of the sum.

    Args:
        streamfunction: ψ of each layer.
        grid: The grid.
        waters: The waters of the grid.
        slip: The slip coefficient, 1 for free slip and 0 for no slip.

    Examples:
        A current of 1 m/s along the southern wall of a box, on cells of 1 m:

        >>> import jax.numpy as jnp
        >>> import numpy as np
        >>> from gridax import CartesianCGrid2D
        >>> from sesmax_ocean._src.qg.coast import Waters, coast_vorticity
        >>> grid = CartesianCGrid2D.from_interior(4, 4, 4.0, 4.0)
        >>> psi = jnp.zeros((1, 6, 6)).at[0, 1].set(-1.0)
        >>> waters = Waters.of(np.ones(grid.shape))
        >>> coast_vorticity(psi, grid, waters, 0.0)[0, 0].tolist()
        [0.0, -2.0, -2.0, -2.0, 0.0, 0.0]
    """
    free = waters.free
    rise, neighbours = jnp.zeros_like(streamfunction), jnp.zeros(free.shape, int)
    for axis, name in ((-1, "x"), (-2, "y")):
        for shift in (1, -1):
            # the ring is never free, so what wraps around is not read
            offshore = jnp.roll(free, shift, axis)
            step = jnp.roll(streamfunction, shift, axis) - streamfunction
            rise = rise + jnp.where(offshore, step, 0.0) / grid.spacing(name) ** 2
            neighbours = neighbours + offshore
    share = jnp.where(neighbours == 1, 2.0, 1.0) * (1.0 - slip)
    return jnp.where(free, 0.0, share * rise)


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


def each_mode(
    solvers: tuple[CapacitanceSolver | MultigridSolver, ...],
    q: Float[Array, "mode y x"],
) -> Float[Array, "mode y x"]:
    """ψ̃ₘ from q̃ₘ, with the solver of each mode.

    Examples:
        A solver is any map of a field, here ×2 and ×3:

        >>> import jax.numpy as jnp
        >>> from sesmax_ocean._src.qg.coast import each_mode
        >>> each_mode(
        ...     (lambda q: 2 * q, lambda q: 3 * q), jnp.ones((2, 1, 1))
        ... ).tolist()
        [[[2.0]], [[3.0]]]
    """
    modes = [solver(q[m]) for m, solver in enumerate(solvers)]
    return jnp.stack(modes).astype(q.dtype)


@eqx.filter_custom_jvp
def _solve(
    solvers: tuple[CapacitanceSolver, ...],
    q: Float[Array, "mode y x"],
    lambdas: Float[Array, " mode"],
) -> Float[Array, "mode y x"]:
    del lambdas
    return each_mode(solvers, q)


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
    dpsi = jax.jvp(lambda q: each_mode(solvers, q), (q,), (source,))[1]
    return psi, dpsi
