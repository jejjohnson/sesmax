"""A budget of eddy energy that sets the eddy diffusivity (sesmax#447).

The closures take energy from the resolved flow. Instead of losing it, the model
keeps it in one more field, the energy ``e`` of the eddies the grid does not carry.
Bottom friction drains it, the mean flow moves it, and its square root is the speed
that sets the diffusivity (Jansen et al., 2019). The gains are computed from the same
fluxes that act on the resolved flow, so the budget closes to rounding.
"""

from __future__ import annotations

import equinox as eqx
import gridax
import jax.numpy as jnp
from gridax import CartesianCGrid2D, Mask2D
from gridax.schemes import TVD, Scheme
from jaxtyping import Array, Float, PyTree

from sesmax_core import as_parameter
from sesmax_core.fields import tendency_of, values
from sesmax_param._src._cgrid import cell_width, cells, open_faces
from sesmax_param._src.parameterizations._base import Parameterization
from sesmax_param._src.parameterizations.resolution import ResolutionFunction
from sesmax_param._src.parameterizations.thickness import ThicknessDiffusion, per_mass
from sesmax_param._src.parameterizations.viscosity import (
    _PERIODIC,
    Wall,
    _check,
    _velocity,
)


#: The face values of the energy: second order where it is smooth.
_VAN_LEER = TVD("van_leer")


class EddyEnergy(Parameterization):
    """Eddies fed by the resolved flow, which flatten its layers.

    The energy ``e`` [m²/s²] of the unresolved eddies, per unit mass of the column,

        ∂ₜe = ė_GM + ė_ν₄ - ė_diss - H⁻¹ ∇·(∑_k h_k u_k e - H K_e ∇e),

    gains what `ThicknessDiffusion` releases and, with ``biharmonic_viscosity``, what
    that viscosity takes from the flow. It loses

        ė_diss = (c_d / H) √(e + |u_bot|² + U_bg²) e

    to the bottom. It sets the diffusivity of the layers,

        K = c U_e min(Δ, √(U_e / β)) R,   U_e = √(2e + ε²),

    and its own, ``K_e``, which is ``K`` without the resolution function ``R``.

    Jansen et al. (2019) print the loss without the ``1 / H``. The units need it, and
    with it ``c_d = 0.03`` is a decay over 15 days for weak eddies in 4000 m of water.

    The term writes three things: the energy, the thicknesses, and with a biharmonic
    viscosity the velocities. For layers of thickness ``h_k`` that viscosity is

        h_k ∂ₜu_k = -∇·(2 h_k ν₄ E(L_k)),   L_k = h_k⁻¹ ∇·(2 h_k E(u_k)),

    which makes no momentum and takes ``ν₄ h_k |L_k|²`` from the flow, never less than
    zero.

    What closes is the work of the closures: the potential energy that the thickness
    flux releases and the kinetic energy that the viscosity takes at a given
    thickness. The water that the thickness flux moves also carries its kinetic energy
    ``½ |u_k|²`` along, which the paper leaves out, and so does this term.

    With ``dt`` the energy stays non-negative for any step of forward Euler, and of the
    strong-stability-preserving Runge-Kutta schemes, which are made of such steps: the
    loss is implicit in ``e``, and `gridax.limit_outflow` bounds what leaves a cell.
    The layers are limited as in `ThicknessDiffusion`. What remains
    explicit is ``Δt ≤ Δ² / (4 K_e)`` for the diffusion of the energy and of the
    interfaces (``K ≤ K_e``), beyond which the energy is noisy, and
    ``Δt ≤ Δ⁴ / (32 ν₄)`` for the flow, which holds for layers of an even thickness
    and halves where neighbouring cells differ by a factor of ten or more.

    The energy at rest is zero, where ``ε`` leaves a seed of a diffusivity, without
    which eddies would never start, and keeps the gradients finite.

    The energy returned to the resolved flow by a negative viscosity is not here.

    The grid is a leaf, as in `Smagorinsky`: train only ``efficiency`` and ``drag``.

    Attributes:
        efficiency: The mixing efficiency ``c``, a leaf; 0.6 in the paper.
        drag: The coefficient ``c_d`` of the bottom friction, a leaf; 0.03.
        reduced_gravity: ``g′_k`` [m/s²] at the interface over each layer.
        depth: The depth ``H`` [m] of the water at rest, a number or a field at T.
        grid: A 2-D Cartesian C-grid.
        beta: The gradient ``β`` [1/(m s)] of the Coriolis parameter that bounds the
            size of an eddy: over a flat bottom ``|∂_y f|``, over a sloping one the
            magnitude of ``β ŷ - f ∇H / H``. A number or a field at T; zero for no
            bound.
        resolution: How much of the closure the grid needs, or ``None`` for all.
        wavenumber: The deformation wavenumber [1/m] that ``resolution`` reads.
        biharmonic_viscosity: ``ν₄`` [m⁴/s] of the velocities, a leaf, or ``None``.
        background_speed: The speed ``U_bg`` [m/s] of the tides and other flows near
            the bottom that the model does not have.
        floor: The guard ``ε`` [m/s].
        field: The name of the energy in the state, at T.
        thickness: The name of the thicknesses, ``(layer, y, x)`` at T.
        velocity: The names of the velocities, at U and V.
        wall: ``"closed"`` (the default) or ``"periodic"``.
        seabed: The height [m] of the seabed at T, or ``None`` for a flat one.
        mask: The wet cells of ``grid``, or ``None``; closed walls only.
        dt: The time step [s], or ``None`` for the plain tendency.
        scheme: The scheme of the transport of the energy.

    Examples:
        An interface that slopes feeds eddies at rest:

        >>> import equinox as eqx
        >>> import gridax
        >>> import jax.numpy as jnp
        >>> from sesmax_param.parameterizations import EddyEnergy
        >>> class Layers(eqx.Module):
        ...     thickness: jnp.ndarray
        ...     u: jnp.ndarray
        ...     v: jnp.ndarray
        ...     eddy_energy: jnp.ndarray
        >>> grid = gridax.CartesianCGrid2D.from_interior(4, 4, 4e5, 4e5)
        >>> tilt = 50.0 * jnp.arange(6) * jnp.ones(grid.shape)
        >>> still = jnp.zeros((2, *grid.shape))
        >>> state = Layers(
        ...     thickness=jnp.stack([1000.0 - tilt, 3000.0 + tilt]),
        ...     u=still,
        ...     v=still,
        ...     eddy_energy=jnp.zeros(grid.shape),
        ... )
        >>> eddies = EddyEnergy(
        ...     reduced_gravity=jnp.array([9.81, 0.02]), depth=4000.0, grid=grid
        ... )
        >>> bool(eddies(0.0, state).eddy_energy[2, 2] > 0.0)
        True

    References:
        Jansen et al. (2019), Toward an energetically consistent, resolution aware
        parameterization of ocean mesoscale eddies, J. Adv. Model. Earth Syst. 11,
        2844-2860, doi:10.1029/2019MS001750, eqs. (1)-(4), (6) and (8)-(10).
    """

    efficiency: Float[Array, ""] = eqx.field(
        converter=as_parameter, default=0.6, kw_only=True
    )
    drag: Float[Array, ""] = eqx.field(
        converter=as_parameter, default=0.03, kw_only=True
    )
    reduced_gravity: Float[Array, " layer"] = eqx.field(converter=jnp.asarray)
    depth: float | Float[Array, "y x"]
    grid: CartesianCGrid2D
    beta: float | Float[Array, "*field"] = 0.0
    resolution: ResolutionFunction | None = None
    wavenumber: float | Float[Array, "*field"] | None = None
    biharmonic_viscosity: Float[Array, ""] | None = eqx.field(
        converter=lambda nu: None if nu is None else as_parameter(nu), default=None
    )
    background_speed: float = eqx.field(static=True, default=0.1)
    floor: float = eqx.field(static=True, default=1e-4)
    field: str = eqx.field(static=True, default="eddy_energy")
    thickness: str = eqx.field(static=True, default="thickness")
    velocity: tuple[str, ...] = eqx.field(static=True, default=("u", "v"))
    wall: Wall = eqx.field(static=True, default="closed")
    seabed: Float[Array, "y x"] | None = None
    mask: Mask2D | None = None
    dt: float | None = eqx.field(static=True, default=None)
    scheme: Scheme = eqx.field(static=True, default=_VAN_LEER)

    def __check_init__(self) -> None:
        """Reject bad fields, an unknown wall, a floor or a step out of range."""
        _check(self.velocity, self.wall, self.mask, "EddyEnergy")
        if (self.resolution is None) != (self.wavenumber is None):
            raise ValueError("EddyEnergy takes resolution and wavenumber together.")
        if not self.floor > 0:
            raise ValueError(
                f"EddyEnergy floor must be > 0, got {self.floor!r}; it is the guard ε "
                "[m/s] in √(2e + ε²), and the seed of the first eddies."
            )
        if self.dt is not None and not self.dt > 0:
            raise ValueError(f"EddyEnergy dt must be > 0, got {self.dt!r}.")

    def diffusivity(self, energy: Float[Array, "y x"]) -> Float[Array, "y x"]:
        """``K = c U_e min(Δ, √(U_e / β)) R`` [m²/s] at T, for the layers.

        Args:
            energy: The eddy energy ``e`` [m²/s²] at T.
        """
        kappa = self._mixing(energy)
        if self.resolution is None:
            return kappa
        width = cell_width(self.grid)
        return kappa * self.resolution(width, jnp.asarray(self.wavenumber))

    def thickness_diffusion(self, state: PyTree) -> ThicknessDiffusion:
        """The closure of the layers, with the diffusivity that ``state`` gives."""
        return ThicknessDiffusion(
            self.diffusivity(self._energy(state)),
            reduced_gravity=self.reduced_gravity,
            grid=self.grid,
            field=self.thickness,
            wall=self.wall,
            seabed=self.seabed,
            mask=self.mask,
            dt=self.dt,
        )

    def budget(self, state: PyTree) -> dict[str, Float[Array, "y x"]]:
        """Each part of ``∂ₜe`` [m²/s³] at T, by name.

        ``"release"`` (``ė_GM``) and ``"viscous"`` (``ė_ν₄``) are never negative,
        ``"dissipation"`` (``-ė_diss``) is never positive, and ``"transport"`` sums to
        zero over the box, weighted by the depth. Their sum is the tendency.

        With ``dt`` the loss is implicit, at the energy that the step ends with, and
        ``"dissipation"`` is that one.
        """
        return self._parts(state)[0]

    def __call__(self, t: float, state: PyTree, args: PyTree | None = None) -> PyTree:
        """The tendencies of the energy, the thicknesses and the velocities."""
        parts, tendencies = self._parts(state)
        return tendency_of(state, {self.field: sum(parts.values()), **tendencies})

    def _parts(self, state: PyTree) -> tuple[dict[str, Array], dict[str, Array]]:
        """The budget, and the tendencies of the resolved flow it belongs to."""
        closure = self.thickness_diffusion(state)
        h = closure._thickness(state)
        u, v = self._flow(state)
        energy = self._energy(state)
        name_u, name_v = self.velocity

        flat = closure(0.0, state)
        tendencies = {self.thickness: getattr(flat, self.thickness)}
        gains = {"release": closure.energy_release(state, self.depth)}
        if self.biharmonic_viscosity is not None:
            du, dv, gains["viscous"] = self._viscous(self.biharmonic_viscosity, h, u, v)
            tendencies |= {name_u: du, name_v: dv}
        gains["transport"] = self._transport(energy, h, u, v)

        # the loss at the energy e* the step ends with, or at e if there is no step
        rate, left = self._loss_rate(energy, u[-1], v[-1]), energy
        if self.dt is not None:
            # e* = (e + Δt gains) / (1 + Δt rate) ≥ 0
            left = (energy + self.dt * sum(gains.values())) / (1.0 + self.dt * rate)
        return gains | {"dissipation": -rate * left}, tendencies

    def _cells(self, f: Array) -> Array:
        """A field at T, zero on land, with its ghost ring filled."""
        return cells(f, self.grid, self.wall, self.mask)

    def _energy(self, state: PyTree) -> Float[Array, "y x"]:
        """The eddy energy of the state, never negative."""
        energy = values(getattr(state, self.field))
        # not jnp.maximum, whose gradient at e = 0 is half of the one-sided one
        return self._cells(jnp.where(energy < 0.0, 0.0, energy))

    def _flow(self, state: PyTree) -> tuple[Array, Array]:
        """The velocities of the layers, zero on every shut face."""
        return _velocity(state, self.velocity, self.grid, self.wall, self.mask)

    def _mixing(self, energy: Float[Array, "y x"]) -> Float[Array, "y x"]:
        """``c U_e min(Δ, √(U_e / β))`` [m²/s], with no resolution function."""
        speed = jnp.sqrt(2.0 * energy + self.floor**2)
        beta = jnp.abs(jnp.asarray(self.beta))
        curved = beta > 0.0
        # L_β = √(U_e / β), beyond any Δ where β = 0
        size = jnp.sqrt(speed / jnp.where(curved, beta, 1.0))
        width = cell_width(self.grid)
        length = jnp.where(curved, jnp.minimum(width, size), width)
        return self.efficiency * speed * length

    def _loss_rate(
        self,
        energy: Float[Array, "y x"],
        u: Float[Array, "y x"],
        v: Float[Array, "y x"],
    ) -> Float[Array, "y x"]:
        """``(c_d / H) √(e + |u_bot|² + U_bg²)`` [1/s] at T, zero in the ghost ring."""
        # |u_bot|² = 2 K_bot
        square = 2.0 * gridax.kinetic_energy(u, v, self.grid) + energy
        # ε² besides U_bg², which may be zero
        speed = jnp.sqrt(square + self.background_speed**2 + self.floor**2)
        water = jnp.broadcast_to(jnp.asarray(self.depth), speed.shape)
        wet = water > 0.0
        rate = jnp.where(wet, self.drag * speed / jnp.where(wet, water, 1.0), 0.0)
        return gridax.embed(gridax.interior(rate, self.grid), self.grid)

    def _viscous(
        self,
        nu4: Float[Array, ""],
        h: Float[Array, "layer y x"],
        u: Float[Array, "layer y x"],
        v: Float[Array, "layer y x"],
    ) -> tuple[Array, Array, Float[Array, "y x"]]:
        """The biharmonic tendencies of the velocities, and ``ė_ν₄`` at T."""
        grid, mask, points = self.grid, self.mask, ("U", "V")
        at_faces = [
            gridax.interpolate(h, grid, src="T", dst=at, mask=mask) for at in points
        ]

        def acceleration(u: Array, v: Array) -> list[Array]:
            """``h̄⁻¹ ∇·(2 h E)`` at U and V, zero where a face has no water."""
            forces = gridax.stress_divergence(
                u,
                v,
                h,
                grid,
                mask=mask,
                wall="open" if self.wall == "periodic" else "closed",
            )
            return [
                jnp.where(water > 0.0, force / jnp.where(water > 0.0, water, 1.0), 0.0)
                for force, water in zip(forces, at_faces, strict=True)
            ]

        # L_k = h_k⁻¹ ∇·(2 h_k E(u_k))   (layer, y, x)
        bent = acceleration(u, v)
        if self.wall == "periodic":
            bent = [
                gridax.fill_ghosts(part, grid, _PERIODIC, stagger=at)
                for part, at in zip(bent, points, strict=True)
            ]
        # ∂ₜu_k = -ν₄ h_k⁻¹ ∇·(2 h_k E(L_k)). The stress is self-adjoint, so the flow
        # loses ∑_k u_k · ∇·(2 h_k ν₄ E(L_k)) = ν₄ ∑_k h_k |L_k|²
        du, dv = (-nu4 * part for part in acceleration(*bent))
        losses = []
        for water, part, at in zip(at_faces, bent, points, strict=True):
            loss = nu4 * (water * part**2).sum(axis=0)
            if self.wall == "periodic":
                loss = gridax.fill_ghosts(loss, grid, _PERIODIC, stagger=at)
            losses.append(loss)
        return du, dv, per_mass(losses[0], losses[1], self.depth, grid)

    def _transport(
        self,
        energy: Float[Array, "y x"],
        h: Float[Array, "layer y x"],
        u: Float[Array, "layer y x"],
        v: Float[Array, "layer y x"],
    ) -> Float[Array, "y x"]:
        """``-H⁻¹ ∇·(∑_k h_k u_k e - H K_e ∇e)`` at T."""
        grid, mask = self.grid, self.mask
        bc = _PERIODIC if self.wall == "periodic" else None
        depth = self._cells(jnp.broadcast_to(jnp.asarray(self.depth), grid.shape))
        # H K_e [m³/s]
        mixing = depth * self._cells(self._mixing(energy))
        slopes = gridax.gradient(energy, grid, mask=mask)
        if self.wall == "closed":
            faces = open_faces(grid, mask)
            slopes = [
                jnp.where(wet, slope, 0.0)
                for wet, slope in zip(faces, slopes, strict=True)
            ]
        fluxes = []
        for velocity, slope, axis, at in zip(
            (u, v), slopes, ("x", "y"), ("U", "V"), strict=True
        ):
            # ∑_k h̄_k u_k [m²/s], zero through a wall
            carried = gridax.interpolate(h, grid, src="T", dst=at, mask=mask) * velocity
            flux = gridax.reconstruct(
                energy,
                carried.sum(axis=0),
                grid,
                axis=axis,
                scheme=self.scheme,
                mask=mask,
                bc=bc,
            )
            down = gridax.interpolate(mixing, grid, src="T", dst=at, mask=mask) * slope
            fluxes.append(flux - down)
        if bc is not None:
            fluxes = [
                gridax.fill_ghosts(flux, grid, bc, stagger=at)
                for flux, at in zip(fluxes, ("U", "V"), strict=True)
            ]
        if self.dt is not None:
            fluxes = gridax.limit_outflow(
                fluxes[0],
                fluxes[1],
                depth * energy,
                grid,
                dt=self.dt,
                mask=mask,
                bc=bc,
            )
        outflow = gridax.divergence(fluxes[0], fluxes[1], grid, mask=mask)
        wet = depth > 0.0
        return jnp.where(wet, -outflow / jnp.where(wet, depth, 1.0), 0.0)
