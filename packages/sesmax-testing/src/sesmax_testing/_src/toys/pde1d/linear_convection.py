"""1D linear convection: du/dt + c du/dx = 0."""

from __future__ import annotations

import math
import operator
from typing import Any, ClassVar

import equinox as eqx
import jax.numpy as jnp
from gridax import (
    CartesianCGrid1D,
    CField,
    GridOps,
    Mask1D,
)
from jaxtyping import Array, PyTree

from sesmax_core import Diagnostics, Model, Params, Scales, State, as_parameter
from sesmax_core.fields import each, values
from sesmax_testing._src.toys.pde1d._ghosts import fill_ends


class LinearConvection1DParams(Params):
    """Differentiable parameters for 1D linear convection.

    Args:
        c: Wave speed.
    """

    c: Array


class LinearConvection1DState(State):
    """State for 1D linear convection.

    Args:
        u: Scalar field on T-points, shape ``(Nx,)`` including ghost cells.
    """

    u: Array | CField

    # ``u`` here is a T-point scalar, not a C-grid velocity: it is the
    # transported quantity, and the velocity is a separate coefficient.
    # Its amplitude comes from the initial condition, so there is no
    # scale for it in ``Scales`` and the nondimensionalisation leaves
    # it alone rather than dividing it by ``U``.
    scale_kinds: ClassVar[dict[str, str]] = {"u": "tracer"}


class LinearConvection1DDiagnostics(Diagnostics):
    """Diagnostics for 1D linear convection.

    Args:
        energy: Integrated energy 0.5 * sum(u^2).
    """

    energy: Array


class LinearConvection1D(Model):
    """1D linear convection equation on an Arakawa C-grid.

    Solves ``du/dt + c * du/dx = 0`` where ``c`` is a learnable wave
    speed visible to ``jax.grad``.

    Args:
        params: Differentiable parameters (wave speed ``c``).
        grid: 1D Arakawa C-grid.
        ops: gridax's operations on the grid and the mask.
        mask: Optional 1-D Arakawa C-grid mask (``None`` = all-ocean).
        periodic: Whether to use periodic boundary conditions.
    """

    params: LinearConvection1DParams
    grid: CartesianCGrid1D
    ops: GridOps
    mask: Mask1D | None
    periodic: bool = eqx.field(static=True, default=True)

    def vector_field(
        self, t: float, state: PyTree, args: PyTree | None = None
    ) -> LinearConvection1DState:
        """Compute tendency: du/dt = -c * du/dx."""
        # Flux form: -d(c * u)/dx at T-points
        # 1. Interpolate u to U-points, multiply by c
        flux = each(
            lambda u: self.params.c * u, self.ops.interpolate(state.u, src="T", dst="U")
        )
        # The interpolation leaves the ghost faces at zero, and the first cell
        # reads the one before it. A masked domain is not periodic here.
        if self.periodic and self.mask is None:
            flux = fill_ends(flux, self.grid, periodic=True, at="U")
        # 2. Backward difference of flux: U -> T
        du_dt = each(
            operator.neg, self.ops.difference(flux, axis="x", src="U", dst="T")
        )
        return LinearConvection1DState(u=du_dt)

    def apply_boundary_conditions(self, state: PyTree) -> LinearConvection1DState:
        """Apply boundary conditions to the state."""
        return LinearConvection1DState(
            u=fill_ends(state.u, self.grid, periodic=self.periodic)
        )

    def diagnose(self, state: PyTree) -> LinearConvection1DDiagnostics:
        """Compute energy diagnostic."""
        energy = 0.5 * jnp.sum(values(state.u)[1:-1] ** 2) * self.grid.spacing("x")
        return LinearConvection1DDiagnostics(energy=energy)

    @staticmethod
    def from_nondimensional(
        *,
        nx: int = 100,
        direction: float = 1.0,
        **create_kw: Any,
    ) -> tuple[LinearConvection1D, Scales]:
        r"""Build the model at unit scales instead of SI coefficients.

        Non-dimensional form
        --------------------
        Advective scale set (:meth:`sesmax_core.Scales.advective`) with
        ``L = 1`` and the wave speed as the velocity scale, so ``T = 1``
        and the equation reads ``d_t u + c d_x u = 0`` with ``|c| = 1``.

        Scaling out the *speed* leaves no free dimensionless number,
        but it does not remove the sign: left-going and right-going
        propagation are different problems, and only the magnitude is
        a unit choice. The Courant number is a time-step choice rather
        than a property of the problem, so use ``scales.dt_from_cfl``.


        Args:
            nx: Interior grid cells.
            direction: Propagation direction; normalised to unit speed,
                so any positive value means rightward and any negative
                value leftward.
            **create_kw: Forwarded to :meth:`create` (``periodic``,
                ``mask``).

        Returns:
            ``(model, scales)``. ``scales.dt_from_cfl(C, nx)`` gives a
            step in the same time unit.
        """
        context = "LinearConvection1D.from_nondimensional"
        if not math.isfinite(direction) or direction == 0.0:
            raise ValueError(
                f"{context}: direction must be a finite non-zero number; got "
                f"{direction!r}. Zero has no direction to normalise, and the "
                f"equation would be trivial."
            )
        model = LinearConvection1D.create(
            nx=nx,
            Lx=1.0,
            c=math.copysign(1.0, direction),
            **create_kw,
        )
        return model, Scales.advective(L=1.0, U=1.0)

    @staticmethod
    def create(
        nx: int = 100,
        Lx: float = 2.0,
        c: float = 1.0,
        periodic: bool = True,
        mask: Mask1D | None = None,
    ) -> LinearConvection1D:
        """Convenience factory.

        Args:
            nx: Number of interior grid cells.
            Lx: Domain length.
            c: Wave speed.
            periodic: Use periodic BCs if True, Dirichlet if False.
            mask: Optional 1-D Arakawa C-grid mask (``None`` = all-ocean).

        Returns:
            A ``LinearConvection1D`` model instance.
        """
        grid = CartesianCGrid1D.from_interior(nx, Lx)
        params = LinearConvection1DParams(c=as_parameter(c))
        ops = GridOps(grid, mask)
        return LinearConvection1D(
            params=params,
            grid=grid,
            ops=ops,
            mask=mask,
            periodic=periodic,
        )
