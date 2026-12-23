"""The PV inversion of a layered model in a basin with coasts."""

from __future__ import annotations

from collections.abc import Sequence

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from gridax import CartesianCGrid2D, Mask2D
from gridax.solvers import CapacitanceSolver, build_capacitance_solver
from jaxtyping import Array, Float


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
        wet = np.asarray(mask.wet(at="X", kind="strict")) > 0.5
        # the nodes 1 to N − 1 are inside the walls 0 and N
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
        # The factors are constants; the derivative in λ is written out below.
        frozen = jax.lax.stop_gradient(self)
        rtol = 1e3 * jnp.finfo(lambdas.dtype).eps
        q = eqx.error_if(
            q,
            jnp.any(jnp.abs(lambdas - frozen.lambdas) > rtol * frozen.lambdas),
            "the inversion with a coast is factorised for the Coriolis parameter and "
            "the stratification the model was created with; create it again",
        )

        @jax.custom_jvp
        def solve(
            q: Float[Array, "mode y x"], lambdas: Float[Array, " mode"]
        ) -> Float[Array, "mode y x"]:
            del lambdas
            return frozen._solve(q)

        @solve.defjvp
        def solve_jvp(primals: tuple, tangents: tuple) -> tuple:
            (q, lambdas), (dq, dlambdas) = primals, tangents
            psi = solve(q, lambdas)
            # (∇² − λ) dψ = dq + ψ dλ, the jvp of a linear map, which JAX can transpose
            # where it cannot the map itself
            source = dq + dlambdas[:, None, None] * psi
            return psi, jax.jvp(frozen._solve, (q,), (source,))[1]

        return solve(q, lambdas)

    def _solve(self, q: Float[Array, "mode y x"]) -> Float[Array, "mode y x"]:
        modes = [solver(q[m]) for m, solver in enumerate(self.solvers)]
        return jnp.stack(modes).astype(q.dtype)
