"""2D linear shallow water model."""

from __future__ import annotations

from typing import Any, ClassVar

import equinox as eqx
import jax.numpy as jnp
from geophysix.rotation import beta_plane
from gridax import (
    BC,
    CartesianCGrid2D,
    CField,
    Dirichlet,
    GridOps,
    Mask2D,
    Neumann,
    Periodic,
    fill_ghosts,
    laplacian,
)
from jaxtyping import Array, Float, PyTree

from sesmax_core import Diagnostics, Model, Params, PhysConsts, State, as_parameter
from sesmax_core.fields import each, placed, values
from sesmax_testing._src.toys._diagnostic_ops import fvx_ops, masked


class LinearSW2DState(State):
    """State for the 2D linear shallow water model.

    Args:
        h: Height perturbation (η = h - H₀), shape ``(Ny, Nx)``.
        u: x-velocity on U-points, shape ``(Ny, Nx)``.
        v: y-velocity on V-points, shape ``(Ny, Nx)``.
    """

    h: Float[Array, "Ny Nx"] | CField
    u: Float[Array, "Ny Nx"] | CField
    v: Float[Array, "Ny Nx"] | CField

    # ``h`` is the perturbation, so it is already centred on zero.
    scale_kinds: ClassVar[dict[str, str]] = {"h": "height_anomaly"}


#: The point of each field.
POINTS = LinearSW2DState(h="T", u="U", v="V")
_BOX = BC(x=Periodic(), y=Periodic())
_FLAT, _WALL = Neumann(), Dirichlet(0.0)
#: The boundary conditions of each ``bc_type``: the doubly periodic box, and
#: closed walls with no normal flow and free slip.
BCS = {
    "periodic": LinearSW2DState(h=_BOX, u=_BOX, v=_BOX),
    "wall": LinearSW2DState(
        h=BC(x=_FLAT, y=_FLAT), u=BC(x=_WALL, y=_FLAT), v=BC(x=_FLAT, y=_WALL)
    ),
}


def hold_walls(
    du: Any, dv: Any, grid: CartesianCGrid2D, bc_type: str
) -> tuple[Any, Any]:
    """The velocity tendencies, zero on the faces of a closed wall.

    The integrator applies the boundary conditions to the input of a
    tendency, not to the state it returns, so a tendency on a wall face would
    add up there (sesmax#202). gridax's wall fill sets the normal velocity on
    the wall faces to zero; it leaves every interior value as it is, and
    fills the outermost ghost face, which is refilled before every tendency.

    Args:
        du: The tendency of ``u``, at U.
        dv: The tendency of ``v``, at V.
        grid: The grid.
        bc_type: ``"periodic"``, which holds nothing, or ``"wall"``.

    Returns:
        ``(du, dv)``.
    """
    if bc_type != "wall":
        return du, dv
    walls = BC.wall_normal()
    return (
        fill_ghosts(du, grid, walls, stagger="U"),
        fill_ghosts(dv, grid, walls, stagger="V"),
    )


class LinearSW2DParams(Params):
    """Differentiable parameters for the 2D linear shallow water model.

    Args:
        lateral_viscosity: Harmonic viscosity coefficient nu.
        bottom_drag: Linear bottom drag coefficient kappa.
    """

    lateral_viscosity: Array
    bottom_drag: Array


class LinearSW2DPhysConsts(PhysConsts):
    """Physical constants for the 2D linear shallow water model.

    Args:
        gravity: Gravitational acceleration g.
        f0: Reference Coriolis parameter.
        beta: Meridional gradient of f (β-plane).
        H0: Mean layer depth.
    """

    gravity: Array = eqx.field(converter=jnp.asarray, default=9.81)
    f0: Array = eqx.field(converter=jnp.asarray, default=1e-4)
    beta: Array = eqx.field(converter=jnp.asarray, default=0.0)
    H0: Array = eqx.field(converter=jnp.asarray, default=100.0)


class LinearSW2DDiagnostics(Diagnostics):
    """Diagnostics for the 2D linear shallow water model.

    Args:
        energy: Domain-integrated energy.
        relative_vorticity: ζ = dv/dx - du/dy at X-points.
    """

    energy: Array
    relative_vorticity: Float[Array, "Ny Nx"]


class LinearShallowWater2D(Model):
    r"""2D linear shallow water model on an Arakawa C-grid.

    Solves the linearised shallow water equations::

        dh/dt = -H₀ · (du/dx + dv/dy)
        du/dt = -g · dh/dx + f·v + nu*laplacian(u) - kappa*u
        dv/dt = -g · dh/dy - f·u + nu*laplacian(v) - kappa*v

    Supports both f-plane (β=0) and β-plane Coriolis.

    Args:
        params: Differentiable parameters (viscosity, drag).
        consts: Physical constants (g, f₀, β, H₀), array leaves.
        grid: 2D Arakawa C-grid.
        ops: gridax's operations on the grid and the mask.
        mask: Optional Arakawa C-grid mask (``None`` = all-ocean).
        y_offset: ``y - y0`` at the T-points, from the middle of the domain.
        bc_type: Boundary condition type (``"periodic"`` or ``"wall"``).
    """

    params: LinearSW2DParams
    consts: LinearSW2DPhysConsts
    grid: CartesianCGrid2D
    ops: GridOps
    mask: Mask2D | None
    y_offset: Float[Array, "Ny Nx"]
    bc_type: str = eqx.field(static=True, default="periodic")

    @property
    def f_field(self) -> Float[Array, "Ny Nx"]:
        """The Coriolis field ``f0 + beta (y - y0)`` at T-points, from ``consts``."""
        consts = self.consts
        return beta_plane(self.y_offset, f0=consts.f0, beta=consts.beta, y0=0.0)

    def vector_field(
        self, t: float, state: PyTree, args: PyTree | None = None
    ) -> LinearSW2DState:
        """Compute tendencies for the linear shallow water equations."""
        h, u, v = state.h, state.u, state.v
        g = self.consts.gravity
        H0 = self.consts.H0
        nu = self.params.lateral_viscosity
        kappa = self.params.bottom_drag

        # Mass equation: dh/dt = -H0 * div(u, v)
        dh_dt = each(lambda div: -H0 * div, self.ops.divergence(u, v))

        # Coriolis: du += f*v, dv -= f*u
        f = placed(self.f_field, u, "T")
        du_cor, dv_cor = self.ops.coriolis(u, v, f=f)

        # Pressure gradient and Coriolis, then diffusion and bottom drag
        def momentum(dh: Array, cor: Array, lap: Array, velocity: Array) -> Array:
            return -g * dh + cor + nu * lap - kappa * velocity

        du_dt = each(
            momentum,
            self.ops.difference(h, axis="x", src="T", dst="U"),
            du_cor,
            laplacian(u, self.grid, at="U", mask=self.mask),
            u,
        )
        dv_dt = each(
            momentum,
            self.ops.difference(h, axis="y", src="T", dst="V"),
            dv_cor,
            laplacian(v, self.grid, at="V", mask=self.mask),
            v,
        )

        du_dt, dv_dt = hold_walls(du_dt, dv_dt, self.grid, self.bc_type)
        return LinearSW2DState(h=dh_dt, u=du_dt, v=dv_dt)

    def apply_boundary_conditions(self, state: PyTree) -> LinearSW2DState:
        """Apply boundary conditions (periodic or free-slip wall)."""
        return fill_ghosts(state, self.grid, BCS[self.bc_type], stagger=POINTS)

    def diagnose(self, state: PyTree) -> LinearSW2DDiagnostics:
        """Compute energy and relative vorticity (finitevolX Tier-B ops).

        E = ∑ (H0 KE + ½ g h²) ΔA with KE = ½(ū² + v̄²) at T-points; equal
        to ½ ∑ (g h² + H0 (u² + v²)) ΔA once the ghost ring holds the
        boundary condition (periodic or wall).
        """
        fp = fvx_ops()
        G = self.grid
        h, u, v = values(state.h), values(state.u), values(state.v)
        ke = fp.KineticEnergy(grid=G)(u, v)  # T
        ape = fp.AvailablePE(grid=G, g_prime=self.consts.gravity)(h)  # T
        energy = fp.TotalEnergy(grid=G)(self.consts.H0 * ke, ape)
        zeta = masked(self.mask, "X", fp.RelativeVorticity(grid=G)(u, v))
        return LinearSW2DDiagnostics(energy=energy, relative_vorticity=zeta)

    @staticmethod
    def create(
        nx: int = 64,
        ny: int = 64,
        Lx: float = 1e6,
        Ly: float = 1e6,
        g: float = 9.81,
        f0: float = 1e-4,
        beta: float = 0.0,
        H0: float = 100.0,
        lateral_viscosity: float = 0.0,
        bottom_drag: float = 0.0,
        bc: str = "periodic",
        mask: Mask2D | None = None,
    ) -> LinearShallowWater2D:
        """Convenience factory.

        Args:
            nx: Number of interior cells in x.
            ny: Number of interior cells in y.
            Lx: Domain length in x (m).
            Ly: Domain length in y (m).
            g: Gravitational acceleration (m/s²).
            f0: Reference Coriolis parameter (1/s).
            beta: Meridional gradient of f (1/(m·s)).
            H0: Mean layer depth (m).
            lateral_viscosity: Harmonic viscosity (m²/s).
            bottom_drag: Linear bottom drag (1/s).
            bc: Boundary condition type (``"periodic"`` or ``"wall"``).
            mask: Optional Arakawa C-grid mask (``None`` = all-ocean).

        Returns:
            A ``LinearShallowWater2D`` model instance.
        """
        grid = CartesianCGrid2D.from_interior(nx, ny, Lx, Ly)
        params = LinearSW2DParams(
            lateral_viscosity=as_parameter(lateral_viscosity),
            bottom_drag=as_parameter(bottom_drag),
        )
        consts = LinearSW2DPhysConsts(gravity=g, f0=f0, beta=beta, H0=H0)
        ops = GridOps(grid, mask)

        # Build f(y) = f0 + beta * (y - y0) on full grid
        y = jnp.arange(grid.Ny) * grid.spacing("y")
        y0 = Ly / 2.0
        Y = jnp.broadcast_to(y[:, None], (grid.Ny, grid.Nx))
        y_offset = Y - y0

        return LinearShallowWater2D(
            params=params,
            consts=consts,
            grid=grid,
            ops=ops,
            mask=mask,
            y_offset=y_offset,
            bc_type=bc,
        )
