"""Initial conditions and test cases for the shallow-water and QG models.

Every function takes the model's grid and returns arrays on all of its points,
the ghost ring included. Index (j, i) of a shallow-water field is a cell centre,
x = (i - 1/2) Δx and y = (j - 1/2) Δy, with the velocities half a cell on; that of
a QG field is a corner, x = i Δx and y = j Δy.
"""

from __future__ import annotations

import einx
import jax
import jax.numpy as jnp
import numpy as np
from gridax import BC, CartesianCGrid2D, Extrapolation, GridOps, fill_ghosts
from jaxtyping import Array, ArrayLike, Float, PRNGKeyArray


__all__ = [
    "add_random_noise",
    "at_rest",
    "flat",
    "gaussian_blob",
    "gaussian_mountain",
    "geostrophic_balance",
    "random_vorticity",
    "step_function",
    "uniform_westerly",
    "zonal_jet",
]

_Field = Float[Array, "y x"]
#: Linear extrapolation into the ghost ring, exact for a field linear in space.
_LINEAR = BC(x=Extrapolation(1), y=Extrapolation(1))


def _centres(grid: CartesianCGrid2D) -> tuple[_Field, _Field]:
    """x and y of the T-points, from the south-west corner of the basin.

    Index 0 is the ghost cell, whose centre is half a cell outside.
    """
    # x = (i − ½) Δx
    eastward = (jnp.arange(grid.Nx) - 0.5) * grid.spacing("x")
    # y = (j − ½) Δy
    northward = (jnp.arange(grid.Ny) - 0.5) * grid.spacing("y")
    x_points, y_points = jnp.meshgrid(eastward, northward)
    return x_points, y_points


def at_rest(grid: CartesianCGrid2D, H0: float) -> tuple[_Field, _Field, _Field]:
    """A layer of depth H₀ at rest: h = H₀ and u = v = 0.

    Args:
        grid: The grid.
        H0: The depth H₀ (m).

    Returns:
        ``(h, u, v)``.

    Examples:
        >>> from gridax import CartesianCGrid2D
        >>> grid = CartesianCGrid2D.from_interior(4, 4, 4.0e5, 4.0e5)
        >>> h, u, v = at_rest(grid, 100.0)
        >>> float(h.mean()), float(abs(u).max())
        (100.0, 0.0)

        Every field covers the ghost ring too:

        >>> h.shape, u.shape
        ((6, 6), (6, 6))
    """
    rest = jnp.zeros((grid.Ny, grid.Nx))
    # h = H₀
    thickness = rest + H0
    return thickness, rest, rest


def zonal_jet(
    grid: CartesianCGrid2D,
    *,
    speed: float,
    width: float,
    perturbation: float,
) -> tuple[_Field, _Field]:
    """A Gaussian jet along the middle of the basin, and the wave that breaks it.

    u = U exp(−(y − L_y/2)² / (2 w²)) and v = ε sin(4π x / L_x) times the same
    profile, the start the scenarios call ``"jet"``.

    Args:
        grid: The grid.
        speed: U, the speed on the axis of the jet (m/s).
        width: w, its half-width (m).
        perturbation: ε, the speed of the wave across it (m/s).

    Returns:
        ``(u, v)``.

    Examples:
        >>> from gridax import CartesianCGrid2D
        >>> grid = CartesianCGrid2D.from_interior(9, 9, 9.0e5, 9.0e5)
        >>> u, v = zonal_jet(grid, speed=1.0, width=5.0e4, perturbation=0.01)
        >>> round(float(u.max()), 3)
        1.0

        The wave across the jet is ε at most:

        >>> bool(abs(v).max() <= 0.01)
        True
    """
    x_centres, y_centres = _centres(grid)

    def profile(y: _Field) -> _Field:
        """p(y) = exp(−(y − L_y/2)² / (2 w²))"""
        offset = (y - grid.Ly / 2.0) / width
        return jnp.exp(-0.5 * offset**2)

    # v = ε sin(4π x / L_x) p(y), at V, half a cell north of the centres
    phase = 4.0 * jnp.pi * x_centres / grid.Lx
    y_faces = y_centres + 0.5 * grid.spacing("y")
    wave = perturbation * jnp.sin(phase) * profile(y_faces)
    # u = U p(y), at U, on the rows of the centres
    jet = speed * profile(y_centres)
    return jet, wave


def gaussian_blob(
    grid: CartesianCGrid2D,
    *,
    H0: float,
    amplitude: float,
    center: tuple[float, float],
    width: float,
) -> _Field:
    """A layer with a Gaussian bump: h = H₀ + A exp(−‖s − s₀‖² / (2 w²)).

    The start of a geostrophic adjustment, the one the scenarios call
    ``"gaussian_eddy"``; a negative A makes a low.

    Args:
        grid: The grid.
        H0: The depth H₀ around the bump (m).
        amplitude: A, its height (m).
        center: s₀ = (x₀, y₀), its centre (m).
        width: w, its width (m).

    Returns:
        ``h``.

    Examples:
        >>> from gridax import CartesianCGrid2D
        >>> grid = CartesianCGrid2D.from_interior(9, 9, 9.0e5, 9.0e5)
        >>> h = gaussian_blob(
        ...     grid, H0=100.0, amplitude=1.0, center=(4.5e5, 4.5e5), width=5.0e4
        ... )
        >>> float(h.max())
        101.0

        A negative amplitude makes a low:

        >>> low = gaussian_blob(
        ...     grid, H0=100.0, amplitude=-1.0, center=(4.5e5, 4.5e5), width=5.0e4
        ... )
        >>> float(low.min())
        99.0
    """
    x_points, y_points = _centres(grid)
    # ‖s − s₀‖² / w²
    distance = ((x_points - center[0]) / width) ** 2
    distance = distance + ((y_points - center[1]) / width) ** 2
    # h = H₀ + A exp(−‖s − s₀‖² / (2 w²))
    bump = amplitude * jnp.exp(-0.5 * distance)
    return H0 + bump


def uniform_westerly(
    grid: CartesianCGrid2D, *, H0: float, U: float, f0: float, g: float
) -> tuple[_Field, _Field, _Field]:
    """An eastward flow in geostrophic balance on an f-plane.

    u = U, v = 0 and h = H₀ − (U f₀ / g)(y − L_y/2), so that f₀ u = −g ∂ᵧh.

    Args:
        grid: The grid.
        H0: The depth H₀ on the middle line (m).
        U: The speed U (m/s).
        f0: The Coriolis parameter f₀ (1/s).
        g: Gravity g (m/s²).

    Returns:
        ``(h, u, v)``.

    Examples:
        >>> from gridax import CartesianCGrid2D
        >>> grid = CartesianCGrid2D.from_interior(8, 8, 8.0e5, 8.0e5)
        >>> h, u, v = uniform_westerly(grid, H0=100.0, U=0.1, f0=1.0e-4, g=9.81)
        >>> bool(h[0, 0] > h[-1, 0])
        True

        The flow is the same everywhere:

        >>> bool((u == u[0, 0]).all()), float(abs(v).max())
        (True, 0.0)
    """
    _, y_points = _centres(grid)
    # −∂ᵧh = U f₀ / g
    slope = U * f0 / g
    # h = H₀ − (U f₀ / g)(y − L_y/2)
    thickness = H0 - slope * (y_points - grid.Ly / 2.0)
    zonal_velocity = jnp.full_like(thickness, U)
    meridional_velocity = jnp.zeros_like(thickness)
    return thickness, zonal_velocity, meridional_velocity


def step_function(
    grid: CartesianCGrid2D, *, H0: float, amplitude: float, x0: float
) -> _Field:
    """A dam break: h = H₀ + A west of x₀ and H₀ east of it.

    The test of a scheme's fronts and of a shock.

    Args:
        grid: The grid.
        H0: The depth H₀ east of the step (m).
        amplitude: A, the height of the step (m).
        x0: x₀, where it stands (m).

    Returns:
        ``h``.

    Examples:
        >>> from gridax import CartesianCGrid2D
        >>> grid = CartesianCGrid2D.from_interior(4, 4, 4.0, 4.0)
        >>> step_function(grid, H0=1.0, amplitude=1.0, x0=2.5)[2].tolist()
        [2.0, 2.0, 2.0, 1.0, 1.0, 1.0]

        A step west of the grid leaves the layer flat:

        >>> float(step_function(grid, H0=1.0, amplitude=1.0, x0=-1.0).max())
        1.0
    """
    x_points, _ = _centres(grid)
    west = x0 > x_points
    # h = H₀ + A where x < x₀, H₀ elsewhere
    return H0 + amplitude * west


def random_vorticity(
    grid: CartesianCGrid2D,
    *,
    amplitude: float,
    k_peak: float,
    k_width: float,
    seed: int,
) -> _Field:
    """A vorticity of random phases with a ring spectrum, zero on the walls.

    The field is a sine series q = Σₘₙ aₘₙ sin(mπ x / L_x) sin(nπ y / L_y), which
    vanishes on the walls at the corners 0 and N. Each aₘₙ is a standard normal
    draw of the generator ``seed`` times the envelope
    exp(−(K − K_peak)² / (2 K_width²)) of the mode number K = √(m² + n²), and the
    field is scaled to the root mean square ``amplitude`` (1/s) over the
    interior. The draw is NumPy's, on the host.

    Args:
        grid: The grid.
        amplitude: The root mean square over the interior (1/s).
        k_peak: K_peak, the mode number of the peak of the spectrum.
        k_width: K_width, its width, in mode numbers.
        seed: The seed of the draw.

    Returns:
        ``q``.

    Examples:
        >>> from gridax import CartesianCGrid2D
        >>> grid = CartesianCGrid2D.from_interior(16, 16, 1.0e6, 1.0e6)
        >>> q = random_vorticity(
        ...     grid, amplitude=1.0e-5, k_peak=6.0, k_width=2.0, seed=0
        ... )
        >>> float(abs(q[:, 0]).max()), bool(abs(q[:, -2]).max() < 1e-18)
        (0.0, True)

        The same seed draws the same field:

        >>> again = random_vorticity(
        ...     grid, amplitude=1.0e-5, k_peak=6.0, k_width=2.0, seed=0
        ... )
        >>> bool((q == again).all())
        True
    """
    num_x, num_y = grid.Nx - 2, grid.Ny - 2
    rng = np.random.default_rng(int(seed))
    modes_x = np.arange(1, num_x)
    modes_y = np.arange(1, num_y)
    # m and n on the grid of modes (n, m)
    mode_grid_x = einx.id("mode_x -> mode_y mode_x", modes_x, mode_y=modes_y.size)
    mode_grid_y = einx.id("mode_y -> mode_y mode_x", modes_y, mode_x=modes_x.size)
    # K = √(m² + n²)
    mode_number = np.hypot(mode_grid_x, mode_grid_y)
    # exp(−(K − K_peak)² / (2 K_width²))
    envelope = np.exp(-0.5 * ((mode_number - k_peak) / k_width) ** 2)
    # aₘₙ
    draws = rng.standard_normal(mode_number.shape)
    coefficients = envelope * draws
    # sin(mπ i / N_x) on the points i = 0, …, N_x + 1 of the array
    points_x = np.arange(num_x + 2)
    phase_x = einx.multiply("mode_x, x -> mode_x x", modes_x, points_x)
    sin_x = np.sin(np.pi * phase_x / num_x)
    # sin(nπ j / N_y) on the points j = 0, …, N_y + 1
    points_y = np.arange(num_y + 2)
    phase_y = einx.multiply("mode_y, y -> mode_y y", modes_y, points_y)
    sin_y = np.sin(np.pi * phase_y / num_y)
    # q = Σₘₙ aₘₙ sin(nπ j / N_y) sin(mπ i / N_x)
    vorticity = einx.dot(
        "mode_y y, mode_y mode_x, mode_x x -> y x", sin_y, coefficients, sin_x
    )
    # the root mean square over the interior
    interior = vorticity[1:-1, 1:-1]
    rms = np.sqrt(einx.mean("[y x]", interior**2))
    scaled = amplitude * vorticity / rms
    return jnp.asarray(scaled)


def flat(grid: CartesianCGrid2D) -> _Field:
    """A flat bottom: b = 0 everywhere (m).

    Args:
        grid: The grid.

    Returns:
        The height b of the bottom.

    Examples:
        >>> from gridax import CartesianCGrid2D
        >>> bottom = flat(CartesianCGrid2D.from_interior(4, 4, 4.0, 4.0))
        >>> bottom.shape
        (6, 6)
        >>> float(abs(bottom).max())
        0.0
    """
    return jnp.zeros((grid.Ny, grid.Nx))


def gaussian_mountain(
    grid: CartesianCGrid2D,
    *,
    height: float,
    center: tuple[float, float],
    width: float,
) -> _Field:
    """An isolated mountain: b = b₀ exp(−‖s − s₀‖² / (2 w²)) (m).

    Under water it is a seamount. Args as `gaussian_blob`, with ``height`` its
    peak b₀.

    Args:
        grid: The grid.
        height: b₀, the height of the peak above the bottom (m).
        center: s₀ = (x₀, y₀) (m).
        width: w (m).

    Returns:
        The height b of the bottom.

    Examples:
        >>> from gridax import CartesianCGrid2D
        >>> grid = CartesianCGrid2D.from_interior(9, 9, 9.0e5, 9.0e5)
        >>> b = gaussian_mountain(
        ...     grid, height=500.0, center=(4.5e5, 4.5e5), width=1.0e5
        ... )
        >>> float(b.max())
        500.0

        It is `gaussian_blob` on no layer:

        >>> blob = gaussian_blob(
        ...     grid, H0=0.0, amplitude=500.0, center=(4.5e5, 4.5e5), width=1.0e5
        ... )
        >>> bool((b == blob).all())
        True
    """
    return gaussian_blob(grid, H0=0.0, amplitude=height, center=center, width=width)


def geostrophic_balance(
    h: _Field, f: _Field | float, g: float, grid: CartesianCGrid2D
) -> tuple[_Field, _Field]:
    """The velocity in geostrophic balance with a height on the C-grid.

    u = −(g/f) ∂ᵧh at U and v = (g/f) ∂ₓh at V: gridax takes each derivative of
    h (at T) to the face across which it differences and averages it to the
    other velocity's points, where f is averaged too.
    The ghost rings of ``h`` and of each derivative are filled by linear
    extrapolation first, so the edge cells average four values and a height
    linear in space is balanced exactly. Only the interior is returned; the
    ghost ring is zero.

    Args:
        h: The height h at T (m).
        f: The Coriolis parameter f at T (1/s), a field or a number, nowhere zero.
        g: Gravity g (m/s²).
        grid: The grid.

    Returns:
        ``(u, v)`` at U and V.

    Examples:
        >>> from gridax import CartesianCGrid2D
        >>> grid = CartesianCGrid2D.from_interior(8, 8, 8.0e5, 8.0e5)
        >>> h, U, _ = uniform_westerly(grid, H0=100.0, U=0.1, f0=1.0e-4, g=9.81)
        >>> u, v = geostrophic_balance(h, 1.0e-4, 9.81, grid)
        >>> round(float(u[4, 4]), 4), round(float(v[4, 4]), 4)
        (0.1, 0.0)

        The ghost ring of the velocity is zero:

        >>> float(abs(u[0]).max()), float(abs(v[:, -1]).max())
        (0.0, 0.0)
    """
    ops = GridOps(grid)
    coriolis = jnp.asarray(f, dtype=h.dtype)
    coriolis = jnp.broadcast_to(coriolis, h.shape)
    coriolis = fill_ghosts(coriolis, grid, _LINEAR, stagger="T")
    height = fill_ghosts(h, grid, _LINEAR, stagger="T")

    # --- ∂ᵧh at U ---
    # ∂ᵧh at V, the face across which it differences
    slope_y = ops.difference(height, axis="y", src="T", dst="V")
    slope_y = fill_ghosts(slope_y, grid, _LINEAR, stagger="V")
    slope_y = ops.interpolate(slope_y, src="V", dst="U")

    # --- ∂ₓh at V ---
    # ∂ₓh at U, the face across which it differences
    slope_x = ops.difference(height, axis="x", src="T", dst="U")
    slope_x = fill_ghosts(slope_x, grid, _LINEAR, stagger="U")
    slope_x = ops.interpolate(slope_x, src="U", dst="V")

    # --- balance ---
    coriolis_u = ops.interpolate(coriolis, src="T", dst="U")
    coriolis_v = ops.interpolate(coriolis, src="T", dst="V")
    interior = (slice(1, -1), slice(1, -1))
    # u = −(g/f) ∂ᵧh
    zonal = -g * slope_y[interior] / coriolis_u[interior]
    # v = (g/f) ∂ₓh
    meridional = g * slope_x[interior] / coriolis_v[interior]
    zeros = jnp.zeros_like(height)
    zonal_velocity = zeros.at[interior].set(zonal)
    meridional_velocity = zeros.at[interior].set(meridional)
    return zonal_velocity, meridional_velocity


def add_random_noise(
    field: ArrayLike, amplitude: float, key: PRNGKeyArray
) -> Float[Array, "*shape"]:
    """``field`` plus white noise: x + σ ε, with ε ~ 𝒩(0, I).

    A small perturbation that sets off an instability.

    Args:
        field: The field.
        amplitude: σ, the standard deviation of the noise, in the field's units.
        key: The JAX random key.

    Returns:
        The perturbed field.

    Examples:
        >>> import jax
        >>> import jax.numpy as jnp
        >>> noisy = add_random_noise(jnp.zeros((64, 64)), 0.1, jax.random.key(0))
        >>> 0.09 < float(noisy.std()) < 0.11
        True

        The noise keeps the field's dtype and shape:

        >>> noisy = add_random_noise(
        ...     jnp.ones(3, jnp.float32), 0.0, jax.random.key(0)
        ... )
        >>> noisy.dtype, noisy.tolist()
        (dtype('float32'), [1.0, 1.0, 1.0])
    """
    field = jnp.asarray(field)
    # ε ~ 𝒩(0, I)
    noise = jax.random.normal(key, field.shape, field.dtype)
    # x + σ ε
    return field + amplitude * noise
