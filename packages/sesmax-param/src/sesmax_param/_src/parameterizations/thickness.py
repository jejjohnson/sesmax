"""Thickness diffusion: unresolved eddies flatten the layers (sesmax#446).

In a layered model the interface ``k`` over layer ``k`` lies at the height
``η_k = b + ∑_{j≥k} h_j``. Eddies carry water along the layers so that the interfaces
relax down their slope (Gent and McWilliams, 1990). Integrated over a layer, their
flux is the difference of ``F_k = -κ ∇η_k`` between its two interfaces, so nothing is
added to a column, and the potential energy falls at the rate ``∑_k κ g′_k |∇η_k|²``.

The gradient is on the faces and the divergence is its transpose, so the discrete
energy falls by exactly the sum over the faces of ``-g′_k F_k · ∇η_k``.
"""

from __future__ import annotations

import equinox as eqx
import gridax
import jax.numpy as jnp
from gridax import CartesianCGrid2D, Mask2D
from jaxtyping import Array, Float, PyTree

from sesmax_core import as_parameter
from sesmax_core.fields import tendency_of, values
from sesmax_param._src._cgrid import cell_width, cells, open_faces
from sesmax_param._src.parameterizations._base import Parameterization
from sesmax_param._src.parameterizations.resolution import ResolutionFunction
from sesmax_param._src.parameterizations.viscosity import (
    _PERIODIC,
    Wall,
    _check_wall,
)


class ThicknessDiffusion(Parameterization):
    """Interfaces relax down their slope: ``∂ₜh_k = -∇·(F_k - F_{k+1})``.

    ``F_k = -κ ∇η_k`` on the faces, with ``η_k = b + ∑_{j≥k} h_j`` the height of the
    interface over layer ``k``. It is zero at the surface and at the seabed, so the
    thickness of a column does not change. The potential energy
    ``½ ∑_k g′_k η_k²`` falls at the rate `energy_release` for any ``κ ≥ 0``.

    With ``resolution`` the diffusivity is ``R(Δ k_d) κ``, which fades the closure
    where the grid carries the eddies itself.

    The fluxes telescope, so each interface obeys its own ``∂ₜη_k = ∇·(κ ∇η_k)`` and
    forward Euler is stable for ``Δt ≤ Δ² / (4 κ)``, however thin the layers. Without
    ``dt`` a layer that thins to nothing can go negative. With it, each interface may
    take half of what a layer holds within the step (all of it from the top and the
    bottom layer, which have one interface that moves), by `gridax.limit_outflow`.
    The limited flux still goes down the slope and still adds nothing to a column.
    It bounds this term alone: a flow that empties the same layer needs its own.

    The grid is a leaf, as in `Smagorinsky`: train only the diffusivity.

    Attributes:
        diffusivity: The eddy diffusivity ``κ`` [m²/s], a number or a field at T, a
            leaf.
        reduced_gravity: ``g′_k`` [m/s²] at the interface over each layer. The first
            is that of the surface, which this closure leaves alone.
        grid: A 2-D Cartesian C-grid.
        field: The name of the thicknesses, ``(layer, y, x)`` at T, top layer first.
        wall: ``"closed"`` (the default) for a box with no flux through its walls, or
            ``"periodic"`` for a doubly periodic one.
        resolution: How much of the closure the grid needs, or ``None`` for all.
        wavenumber: The deformation wavenumber ``k_d`` [1/m] that ``resolution``
            reads, a number or a field at T.
        seabed: The height ``b`` [m] of the seabed at T, or ``None`` for a flat one.
        mask: The wet cells of ``grid``, or ``None``; closed walls only.
        dt: The step [s] within which no layer may go negative, or ``None``. With a
            strong-stability-preserving Runge-Kutta scheme it is the step itself.

    Examples:
        An interface 10 m higher in the east relaxes, and the column keeps its 200 m:

        >>> import equinox as eqx
        >>> import gridax
        >>> import jax.numpy as jnp
        >>> from sesmax_param.parameterizations import ThicknessDiffusion
        >>> class Layers(eqx.Module):
        ...     thickness: jnp.ndarray
        >>> grid = gridax.CartesianCGrid2D.from_interior(4, 4, 4e5, 4e5)
        >>> step = 10.0 * (jnp.arange(6) > 2) * jnp.ones(grid.shape)
        >>> state = Layers(thickness=jnp.stack([100.0 - step, 100.0 + step]))
        >>> closure = ThicknessDiffusion(
        ...     1000.0, reduced_gravity=jnp.array([9.81, 0.02]), grid=grid
        ... )
        >>> tendency = closure(0.0, state).thickness
        >>> [round(86400 * float(h), 3) for h in tendency[1, 2, 2:4]]  # m/day
        [0.086, -0.086]
        >>> float(jnp.abs(tendency.sum(0)).max())
        0.0

    References:
        Gent and McWilliams (1990), Isopycnal mixing in ocean circulation models, J.
        Phys. Oceanogr. 20, 150-155. Jansen et al. (2019), J. Adv. Model. Earth Syst.
        11, 2844-2860, doi:10.1029/2019MS001750, eq. (6), for the energy.
    """

    diffusivity: Float[Array, "*field"] = eqx.field(converter=as_parameter)
    reduced_gravity: Float[Array, " layer"] = eqx.field(converter=jnp.asarray)
    grid: CartesianCGrid2D
    field: str = eqx.field(static=True, default="thickness")
    wall: Wall = eqx.field(static=True, default="closed")
    resolution: ResolutionFunction | None = None
    wavenumber: float | Float[Array, "*field"] | None = None
    seabed: Float[Array, "y x"] | None = None
    mask: Mask2D | None = None
    dt: float | None = eqx.field(static=True, default=None)

    def __check_init__(self) -> None:
        """Reject an unknown wall, a periodic mask, a resolution with no wavenumber."""
        _check_wall(self.wall, self.mask, "ThicknessDiffusion")
        if (self.resolution is None) != (self.wavenumber is None):
            raise ValueError(
                "ThicknessDiffusion takes resolution and wavenumber together: the "
                "factor is R(Δ k_d), with k_d from deformation_wavenumber."
            )
        if self.dt is not None and not self.dt > 0:
            raise ValueError(f"ThicknessDiffusion dt must be > 0, got {self.dt!r}.")

    def interface_flux(
        self, state: PyTree
    ) -> tuple[Float[Array, "layer y x"], Float[Array, "layer y x"]]:
        """``F_k = -κ ∇η_k`` [m²/s] at U and V, zero for the surface.

        The flux of the interface over layer ``k`` carries water of that layer one
        way and as much of the layer above it the other way.
        """
        return self._flux(self._thickness(state), *self._slopes(state))

    def energy_release(
        self, state: PyTree, depth: Float[Array, "y x"] | None = None
    ) -> Float[Array, "y x"]:
        """``ė = H⁻¹ ∑_k κ g′_k |∇η_k|²`` [m²/s³] at T, never negative.

        The rate at which the closure takes potential energy, per unit mass of the
        column. Each cell gets half of what its four faces release, so ``∑ H ė ΔxΔy``
        is exactly the rate at which the potential energy of the layers falls.

        Args:
            state: The state, with the thicknesses.
            depth: The depth ``H`` [m] to divide by, or ``None`` for that of the
                column, ``∑_k h_k``.
        """
        slopes = self._slopes(state)
        thickness = self._thickness(state)
        fluxes = self._flux(thickness, *slopes)
        # -∑_k g′_k F_k ∂η_k, on the faces   (y, x)
        on_u, on_v = (
            -jnp.tensordot(self.reduced_gravity, flux * slope, axes=1)
            for flux, slope in zip(fluxes, slopes, strict=True)
        )
        if depth is None:
            depth = thickness.sum(axis=0)
        return per_mass(on_u, on_v, depth, self.grid)

    def __call__(self, t: float, state: PyTree, args: PyTree | None = None) -> PyTree:
        """``∂ₜh_k = -∇·(F_k - F_{k+1})``, zero in every other field."""
        fluxes = self.interface_flux(state)
        # F_k - F_{k+1}, with none through the seabed
        through_x, through_y = (flux - _under(flux) for flux in fluxes)
        tendency = -gridax.divergence(through_x, through_y, self.grid, mask=self.mask)
        return tendency_of(state, {self.field: tendency})

    def _thickness(self, state: PyTree) -> Float[Array, "layer y x"]:
        """The thicknesses, zero on land, with its ghost ring filled."""
        h = jnp.asarray(values(getattr(state, self.field)))
        if h.shape[:-2] != self.reduced_gravity.shape:
            raise ValueError(
                f"ThicknessDiffusion has reduced gravities of shape "
                f"{self.reduced_gravity.shape} for thicknesses of shape {h.shape}; it "
                "needs one per layer."
            )
        return self._cells(h)

    def _cells(self, f: Array) -> Array:
        """A field at T, zero on land, with its ghost ring filled."""
        return cells(f, self.grid, self.wall, self.mask)

    def _filled(self, f: Array, point: str) -> Array:
        """``f`` with its ghost ring wrapped in a periodic box, else as it is."""
        if self.wall == "closed":
            return f
        return gridax.fill_ghosts(f, self.grid, _PERIODIC, stagger=point)

    def _slopes(
        self, state: PyTree
    ) -> tuple[Float[Array, "layer y x"], Float[Array, "layer y x"]]:
        """``∇η_k`` at U and V, zero for the surface and on every shut face.

        A sum of the slopes of the layers and not the slope of their sum: in float32
        a depth of 4000 m would round away the last millimetre of an interface.
        """
        h = self._thickness(state)
        parts = gridax.gradient(h, self.grid)
        beds = (0.0, 0.0)
        if self.seabed is not None:
            beds = gridax.gradient(self._cells(self.seabed), self.grid)
        slopes = []
        faces = open_faces(self.grid, self.mask)
        for part, bed, at, wet in zip(parts, beds, ("U", "V"), faces, strict=True):
            # ∇η_k = ∇b + ∑_{j≥k} ∇h_j
            slope = bed + jnp.cumsum(part[::-1], axis=0)[::-1]
            slope = slope.at[0].set(0.0)
            if self.wall == "closed":
                slope = jnp.where(wet, slope, 0.0)
            slopes.append(self._filled(slope, at))
        return slopes[0], slopes[1]

    def _flux(
        self,
        thickness: Float[Array, "layer y x"],
        slope_x: Float[Array, "layer y x"],
        slope_y: Float[Array, "layer y x"],
    ) -> tuple[Float[Array, "layer y x"], Float[Array, "layer y x"]]:
        """``-κ ∇η_k`` from the slopes, within what the layers hold if ``dt`` is set."""
        kappa_x, kappa_y = self._face_diffusivity()
        flux_x, flux_y = -kappa_x * slope_x, -kappa_y * slope_y
        if self.dt is None:
            return flux_x, flux_y
        grid, bc = self.grid, _PERIODIC if self.wall == "periodic" else None
        # An inner layer gives half to each of its interfaces; the top and the bottom
        # layer have one that moves.   (layer, 1, 1)
        layers = thickness.shape[0]
        share = jnp.full((layers, 1, 1), 0.5).at[0].set(1.0).at[-1].set(1.0)
        held = share * thickness
        # F_k takes from layer k where it goes, and from layer k-1 the other way. A
        # second limit only lowers the flux, so the first one still holds.
        flux_x, flux_y = gridax.limit_outflow(
            flux_x, flux_y, held, grid, dt=self.dt, mask=self.mask, bc=bc
        )
        above = jnp.concatenate([held[:1], held[:-1]])
        back_x, back_y = gridax.limit_outflow(
            -flux_x, -flux_y, above, grid, dt=self.dt, mask=self.mask, bc=bc
        )
        return -back_x, -back_y

    def _face_diffusivity(self) -> tuple[Array, Array]:
        """``R κ`` at U and V, numbers if it is one everywhere."""
        kappa = self.diffusivity
        if self.resolution is not None:
            width = cell_width(self.grid)
            kappa = kappa * self.resolution(width, jnp.asarray(self.wavenumber))
        if jnp.ndim(kappa) == 0:
            return kappa, kappa
        kappa = self._cells(kappa)
        # κ[j, i+½] = ½ (κ[j, i] + κ[j, i+1]), on the faces between two wet cells
        at_u = gridax.interpolate(kappa, self.grid, src="T", dst="U", mask=self.mask)
        at_v = gridax.interpolate(kappa, self.grid, src="T", dst="V", mask=self.mask)
        return self._filled(at_u, "U"), self._filled(at_v, "V")


def per_mass(
    on_u: Float[Array, "y x"],
    on_v: Float[Array, "y x"],
    depth: float | Float[Array, "y x"],
    grid: CartesianCGrid2D,
) -> Float[Array, "y x"]:
    """A power on the faces [m³/s³] per unit mass of the column [m²/s³], at T.

    A cell gets half of each of its four faces, so ``∑_T H ė = ∑_U on_u + ∑_V on_v``
    where the faces of a wall hold nothing. A cell with no water gets zero.
    """
    shared = gridax.interpolate(on_u, grid, src="U", dst="T")
    shared += gridax.interpolate(on_v, grid, src="V", dst="T")
    water = jnp.broadcast_to(jnp.asarray(depth), shared.shape)
    water = gridax.interior(water, grid)
    wet = water > 0.0
    inner = gridax.interior(shared, grid) / jnp.where(wet, water, 1.0)
    return gridax.embed(jnp.where(wet, inner, 0.0), grid)


def _under(flux: Float[Array, "layer y x"]) -> Float[Array, "layer y x"]:
    """The flux of the interface under each layer, zero at the seabed."""
    return jnp.concatenate([flux[1:], jnp.zeros_like(flux[:1])])
