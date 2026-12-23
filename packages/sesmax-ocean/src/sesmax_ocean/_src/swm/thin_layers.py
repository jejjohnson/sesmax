"""Layers of a shallow-water model that thin to almost nothing over a shelf.

An interface that lies at 400 m has nowhere to go where the sea is 20 m deep, so
the layers under it have to vanish there. They keep a few metres instead, held up
by an energy that grows as they thin (Salmon 2002).
"""

from __future__ import annotations

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import optimistix as optx
from jaxtyping import Array, Float

from sesmax_ocean._src.errors import ConfigurationError


#: How much thicker than the thinner of its two cells a face may be.
FACE_RATIO = 10.0


class ThinLayers(eqx.Module):
    """What a layered model does with a layer that has no room.

    Layer k gets the extra energy Vₖ(h) = aₖ h₀⁴ / (6 h²) per area, so its pressure
    gets ψₖ(h) = ∂Vₖ/∂h = −aₖ h₀⁴ / (3 h³), with aₖ = g′ₖ the reduced gravity of the
    interface above it (g′₂ for the top layer). The pressure falls without bound
    as h → 0, so water flows in before the layer is empty. In a layer much thicker
    than h₀ it is nothing: at 40 h₀ it is g′ₖ times 0.05 mm for h₀ = 10 m.

    At rest a layer whose interface would lie D below the seabed is about
    h₀ (h₀ / 3D)^⅓ thick: 1.5 m for D = 1000 m and h₀ = 10 m.

    Attributes:
        thickness: The thickness h₀ (m) at which a layer starts to resist.
        contact_depth: The depth h_w (m) of the water that the wind pushes, each
            layer by the part of it that it fills, so that the wind reaches the
            second layer where the first is thinner. A layer thinner than it rubs
            on its neighbours and on the seabed.
        friction: The coefficient r (m/s) of that friction. A film without it is
            driven down a slope with nothing to hold it, and tears.

    Raises:
        ConfigurationError: If a length is not positive, or the friction negative.

    Examples:
        The pressure of a thin layer, and of a thick one:

        >>> import jax.numpy as jnp
        >>> from sesmax_ocean.swm import ThinLayers
        >>> thin = ThinLayers(thickness=10.0)
        >>> h = jnp.array([[[1.0]], [[1000.0]]])
        >>> pressure = thin.pressure(h, jnp.array([9.81, 0.03]))
        >>> [round(float(p), 6) for p in pressure.ravel()]
        [-100.0, -0.0]

        A thickness has to be positive:

        >>> ThinLayers(thickness=0.0)  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
        ...
        ConfigurationError: ThinLayers: thickness must be positive, got 0.0

    References:
        Salmon (2002), Numerical solution of the two-layer shallow water equations
        with bottom topography, J. Mar. Res. 60, 605-638.
    """

    thickness: float = eqx.field(static=True, default=10.0)
    contact_depth: float = eqx.field(static=True, default=20.0)
    friction: float = eqx.field(static=True, default=1e-3)

    def __check_init__(self) -> None:
        for name in ("thickness", "contact_depth"):
            if not (value := getattr(self, name)) > 0.0:
                raise ConfigurationError(
                    f"ThinLayers: {name} must be positive, got {value}"
                )
        if self.friction < 0.0:
            raise ConfigurationError(
                f"ThinLayers: friction must not be negative, got {self.friction}"
            )

    def _strength(
        self, thickness: Float[Array, "layer ..."], g_prime: Float[Array, " layer"]
    ) -> Float[Array, "layer ..."]:
        """aₖ (h₀ / hₖ)², the part that the energy and the pressure share."""
        # a₁ = g′₂: the gravity of the surface would hold a top layer 7 times thicker
        stiffness = g_prime.at[0].set(g_prime[min(1, g_prime.size - 1)])
        # (h₀ / hₖ)²
        ratio = (self.thickness / thickness) ** 2
        return einx.multiply("layer, layer ... -> layer ...", stiffness, ratio)

    def pressure(
        self, thickness: Float[Array, "layer ..."], g_prime: Float[Array, " layer"]
    ) -> Float[Array, "layer ..."]:
        """ψₖ = −aₖ h₀⁴ / (3 hₖ³) (m²/s²), added to the pressure of each layer."""
        strength = self._strength(thickness, g_prime)
        return -strength * self.thickness**2 / (3.0 * thickness)

    def energy(
        self, thickness: Float[Array, "layer ..."], g_prime: Float[Array, " layer"]
    ) -> Float[Array, "layer ..."]:
        """Vₖ = aₖ h₀⁴ / (6 hₖ²) (m³/s²), whose slope in hₖ is the pressure."""
        return self._strength(thickness, g_prime) * self.thickness**2 / 6.0

    def face_opening(
        self, beside: Float[Array, "layer ..."], jump: Float[Array, "layer ..."]
    ) -> Float[Array, "layer ..."]:
        """φ, the part of a face that is open to a layer, one where it is even.

        A face between 1 m and 1000 m of a layer is 501 m high by the mean, and
        would drain the 1 m in no time. It is held to 10 times the thinner side,
        φ h̄ = min(h̄, 10 min(h₋, h₊)), where min(h₋, h₊) = h̄ − ½ |δh|.

        Args:
            beside: h̄, the mean of the two cells at a face, positive.
            jump: δh, their difference.

        Examples:
            >>> import jax.numpy as jnp
            >>> from sesmax_ocean.swm import ThinLayers
            >>> ThinLayers().face_opening(
            ...     jnp.array([500.0, 50.0]), jnp.array([999.0, 10.0])
            ... ).round(4).tolist()
            [0.01, 1.0]
        """
        thinner = 1.0 - 0.5 * jnp.abs(jump) / beside
        return jnp.clip(FACE_RATIO * thinner, 0.0, 1.0)

    def wind_share(
        self, thickness: Float[Array, "layer ..."]
    ) -> Float[Array, "layer ..."]:
        """wₖ, the part of the stress that pushes each layer; they add up to one.

        Layer k takes the part of the upper h_w metres that it fills, so that
        stress / hₖ is never more than stress / h_w, unless the water itself is
        shallower.

        Examples:
            >>> import jax.numpy as jnp
            >>> from sesmax_ocean.swm import ThinLayers
            >>> ThinLayers(contact_depth=20.0).wind_share(
            ...     jnp.array([15.0, 400.0, 1000.0])
            ... ).tolist()
            [0.75, 0.25, 0.0]
        """
        # the depth of the bottom of each layer, no deeper than h_w
        reached = jnp.minimum(jnp.cumsum(thickness, axis=0), self.contact_depth)
        # what each layer fills
        filled = jnp.diff(reached, axis=0, prepend=0.0)
        return filled / reached[-1]

    def friction_force(
        self, velocity: Float[Array, "layer ..."], thickness: Float[Array, "layer ..."]
    ) -> Float[Array, "layer ..."]:
        """The friction (m²/s²) on each layer from those it touches and the seabed.

        τₖ = rₖ (uₖ − uₖ₊₁) between layer k and the one under it, with the seabed at
        rest under the lowest, and rₖ = r (1 − min(hₖ, hₖ₊₁) / h_w)₊. The force on
        layer k is τₖ₋₁ − τₖ, so that the layers keep their momentum but for what
        the seabed takes. Between two layers thicker than h_w there is none.

        Args:
            velocity: uₖ at the faces.
            thickness: The thickness of the layers there.

        Examples:
            A film 2 m thick on the seabed, under water that moves:

            >>> import jax.numpy as jnp
            >>> from sesmax_ocean.swm import ThinLayers
            >>> ThinLayers(friction=1e-3).friction_force(
            ...     jnp.array([1.0, 0.0]), jnp.array([18.0, 2.0])
            ... ).round(6).tolist()
            [-0.0009, 0.0009]
        """
        # min(hₖ, hₖ₊₁), and h_K over the seabed
        below = jnp.concatenate([thickness[1:], thickness[-1:]])
        thinner = jnp.minimum(thickness, below)
        contact = jnp.clip(1.0 - thinner / self.contact_depth, 0.0, 1.0)
        # τₖ = rₖ (uₖ − uₖ₊₁), with u = 0 at the seabed
        under = jnp.concatenate([velocity[1:], jnp.zeros_like(velocity[:1])])
        stress = self.friction * contact * (velocity - under)
        # τₖ₋₁ − τₖ, with no friction on the surface
        return -jnp.diff(stress, axis=0, prepend=0.0)


def cut_layers(
    seabed: Float[Array, "y x"], depths: Float[Array, " layer"]
) -> Float[Array, "layer y x"]:
    """The thickness of each layer between flat interfaces, cut off by the seabed.

    A layer that lies under the seabed has none.

    Args:
        seabed: The height b (m) of the seabed over the depth Σₖ Hₖ.
        depths: The thickness Hₖ (m) of each layer over a flat bottom.

    Examples:
        Over a shelf 500 m deep the second of three layers is cut, the third gone:

        >>> import jax.numpy as jnp
        >>> from sesmax_ocean._src.swm.thin_layers import cut_layers
        >>> cut_layers(
        ...     jnp.array([[3500.0]]), jnp.array([400.0, 1100.0, 2500.0])
        ... ).ravel().tolist()
        [400.0, 100.0, 0.0]
    """
    # the height of the top of each layer over the depth Σₖ Hₖ
    tops = jnp.cumsum(depths[::-1])[::-1]
    # what is left of the layer over the seabed, no more than Hₖ but in the lowest,
    # which is thicker in a trench
    room = einx.subtract("layer, y x -> layer y x", tops, seabed)
    most = depths.at[-1].set(jnp.inf)
    return jnp.clip(room, 0.0, einx.id("layer -> layer y x", most, y=1, x=1))


def resting_thickness(
    thin: ThinLayers,
    seabed: Float[Array, "y x"],
    depths: Float[Array, " layer"],
    g_prime: Float[Array, " layer"],
) -> Float[Array, "layer y x"]:
    """The thickness of the layers at rest over a seabed, with the thin ones.

    At rest the pressure Pₖ of each layer is the same in every column, that of
    the column over the depth Σₖ Hₖ. Divided by g′ₖ, the difference of two layers
    is a height,

    ηₖ + (ψₖ(hₖ) − ψₖ₋₁(hₖ₋₁)) / g′ₖ = the same at hₖ = Hₖ,

    with ηₖ = b + Σⱼ≥ₖ (hⱼ − Hⱼ) and ψ₀ = 0: K equations for K thicknesses. The
    energy is convex in them, so there is one solution.

    Algorithm:
        1. Start from the layers cut by the seabed, plus the thickness that a
           squeezed layer has.
        2. Solve for log hₖ, which keeps hₖ > 0, in each column.

    Args:
        thin: The energy of the thin layers.
        seabed: The height b (m) of the seabed over the depth Σₖ Hₖ.
        depths: The thickness Hₖ (m) of each layer over a flat bottom.
        g_prime: The reduced gravities g′ₖ (m/s²).

    Examples:
        A shelf 20 m deep under layers of 400 m and 3600 m. The lower one keeps
        2 m, and the surface stays where it was to a millimetre:

        >>> import jax.numpy as jnp
        >>> from sesmax_ocean.swm import ThinLayers
        >>> from sesmax_ocean._src.swm.thin_layers import resting_thickness
        >>> h = resting_thickness(
        ...     ThinLayers(),
        ...     jnp.array([[3980.0]]),
        ...     jnp.array([400.0, 3600.0]),
        ...     jnp.array([9.81, 0.02]),
        ... )
        >>> [round(float(value), 1) for value in h.ravel()]
        [18.0, 2.0]
    """

    def heights(
        thickness: Float[Array, " layer"], b: Float[Array, ""]
    ) -> Float[Array, " layer"]:
        # ηₖ = b + Σⱼ≥ₖ (hⱼ − Hⱼ)
        interfaces = b + jnp.cumsum((thickness - depths)[::-1])[::-1]
        # ψₖ − ψₖ₋₁
        pressure = thin.pressure(thickness, g_prime)
        step = jnp.diff(pressure, prepend=0.0)
        # as a share of the depth, so that one tolerance serves every precision
        return (interfaces + step / g_prime) / depths.sum()

    reference = heights(depths, jnp.zeros_like(seabed[0, 0]))

    def column(
        start: Float[Array, " layer"], b: Float[Array, ""]
    ) -> Float[Array, " layer"]:
        # Newton doubles the digits at each step, so half of them are enough to stop
        tolerance = float(jnp.finfo(start.dtype).eps) ** 0.5
        solution = optx.root_find(
            lambda log, _: heights(jnp.exp(log), b) - reference,
            optx.Newton(rtol=tolerance, atol=tolerance),
            jnp.log(start),
            max_steps=64,
        )
        return jnp.exp(solution.value)

    cut = cut_layers(seabed, depths)
    start = cut + 0.2 * thin.thickness
    by_column = jax.vmap(jax.vmap(column, in_axes=(1, 0), out_axes=1), (1, 0), 1)
    return by_column(start, seabed)
