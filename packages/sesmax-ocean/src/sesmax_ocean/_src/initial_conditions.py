"""Initial conditions and test cases for the shallow-water and QG models.

Every function takes the model's grid and returns arrays on all of its points,
the ghost ring included, with ``x = i Δx`` and ``y = j Δy`` at index ``(j, i)``,
as the models' own factories lay out their fields.
"""

from __future__ import annotations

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

_Field = Float[Array, "Ny Nx"]
#: Linear extrapolation into the ghost ring, exact for a field linear in space.
_LINEAR = BC(x=Extrapolation(1), y=Extrapolation(1))


def _points(grid: CartesianCGrid2D) -> tuple[_Field, _Field]:
    """``x`` and ``y``, ``i Δx`` and ``j Δy``, on every point of the array."""
    x = jnp.arange(grid.Nx) * grid.spacing("x")
    y = jnp.arange(grid.Ny) * grid.spacing("y")
    X, Y = jnp.meshgrid(x, y)
    return X, Y


def at_rest(grid: CartesianCGrid2D, H0: float) -> tuple[_Field, _Field, _Field]:
    """A layer of depth ``H0`` at rest: ``h = H0``, ``u = v = 0``.

    Args:
        grid: The grid.
        H0: The depth (m).

    Returns:
        ``(h, u, v)``.

    Examples:
        >>> from gridax import CartesianCGrid2D
        >>> grid = CartesianCGrid2D.from_interior(4, 4, 4.0e5, 4.0e5)
        >>> h, u, v = at_rest(grid, 100.0)
        >>> float(h.mean()), float(abs(u).max())
        (100.0, 0.0)
    """
    rest = jnp.zeros((grid.Ny, grid.Nx))
    return rest + H0, rest, rest


def zonal_jet(
    grid: CartesianCGrid2D,
    *,
    speed: float,
    width: float,
    perturbation: float,
) -> tuple[_Field, _Field]:
    """A Gaussian jet along the middle of the basin, and the wave that breaks it.

    ``u = U exp(-(y - Ly/2)² / (2 w²))`` and ``v = ε sin(4π x / Lx)`` times the
    same profile, the start the scenarios call ``"jet"``.

    Args:
        grid: The grid.
        speed: ``U``, the speed on the axis of the jet (m/s).
        width: ``w``, its half-width (m).
        perturbation: ``ε``, the speed of the wave across it (m/s).

    Returns:
        ``(u, v)``.

    Examples:
        >>> from gridax import CartesianCGrid2D
        >>> grid = CartesianCGrid2D.from_interior(8, 8, 8.0e5, 8.0e5)
        >>> u, v = zonal_jet(grid, speed=1.0, width=5.0e4, perturbation=0.01)
        >>> round(float(u.max()), 3)
        1.0
    """
    X, Y = _points(grid)
    profile = jnp.exp(-0.5 * ((Y - grid.Ly / 2.0) / width) ** 2)
    wave = perturbation * jnp.sin(4.0 * jnp.pi * X / grid.Lx) * profile
    return speed * profile, wave


def gaussian_blob(
    grid: CartesianCGrid2D,
    *,
    H0: float,
    amplitude: float,
    center: tuple[float, float],
    width: float,
) -> _Field:
    """A layer with a Gaussian bump: ``h = H0 + A exp(-|x - x₀|² / (2 s²))``.

    The start of a geostrophic adjustment, the one the scenarios call
    ``"gaussian_eddy"``; a negative ``A`` makes a low.

    Args:
        grid: The grid.
        H0: The depth around the bump (m).
        amplitude: ``A``, its height (m).
        center: ``(x₀, y₀)``, its centre (m).
        width: ``s``, its width (m).

    Returns:
        ``h``.

    Examples:
        >>> from gridax import CartesianCGrid2D
        >>> grid = CartesianCGrid2D.from_interior(8, 8, 8.0e5, 8.0e5)
        >>> h = gaussian_blob(
        ...     grid, H0=100.0, amplitude=1.0, center=(4.0e5, 4.0e5), width=5.0e4
        ... )
        >>> float(h.max())
        101.0
    """
    X, Y = _points(grid)
    distance = ((X - center[0]) / width) ** 2
    distance = distance + ((Y - center[1]) / width) ** 2
    return H0 + amplitude * jnp.exp(-0.5 * distance)


def uniform_westerly(
    grid: CartesianCGrid2D, *, H0: float, U: float, f0: float, g: float
) -> tuple[_Field, _Field, _Field]:
    """An eastward flow in geostrophic balance on an f-plane.

    ``u = U``, ``v = 0`` and ``h = H0 - (U f₀ / g)(y - Ly/2)``, so that
    ``f₀ u = -g ∂h/∂y``.

    Args:
        grid: The grid.
        H0: The depth on the middle line (m).
        U: The speed (m/s).
        f0: The Coriolis parameter (1/s).
        g: Gravity (m/s²).

    Returns:
        ``(h, u, v)``.

    Examples:
        >>> from gridax import CartesianCGrid2D
        >>> grid = CartesianCGrid2D.from_interior(8, 8, 8.0e5, 8.0e5)
        >>> h, u, v = uniform_westerly(grid, H0=100.0, U=0.1, f0=1.0e-4, g=9.81)
        >>> bool(h[0, 0] > h[-1, 0])
        True
    """
    _, Y = _points(grid)
    h = H0 - (U * f0 / g) * (Y - grid.Ly / 2.0)
    return h, jnp.full_like(h, U), jnp.zeros_like(h)


def step_function(
    grid: CartesianCGrid2D, *, H0: float, amplitude: float, x0: float
) -> _Field:
    """A dam break: ``h = H0 + A`` west of ``x₀`` and ``H0`` east of it.

    The test of a scheme's fronts and of a shock.

    Args:
        grid: The grid.
        H0: The depth east of the step (m).
        amplitude: ``A``, the height of the step (m).
        x0: Where it stands (m).

    Returns:
        ``h``.

    Examples:
        >>> from gridax import CartesianCGrid2D
        >>> grid = CartesianCGrid2D.from_interior(4, 4, 4.0, 4.0)
        >>> step_function(grid, H0=1.0, amplitude=1.0, x0=2.5)[2].tolist()
        [2.0, 2.0, 2.0, 1.0, 1.0, 1.0]
    """
    X, _ = _points(grid)
    return H0 + amplitude * (x0 > X)


def random_vorticity(
    grid: CartesianCGrid2D,
    *,
    amplitude: float,
    k_peak: float,
    k_width: float,
    seed: int,
) -> _Field:
    """A vorticity of random phases with a ring spectrum, zero on the walls.

    The field is a sine series ``Σ a_mn sin(m π x / Lx) sin(n π y / Ly)``,
    which vanishes on the walls at the corners ``0`` and ``N``. Each ``a_mn``
    is a standard normal draw of the generator ``seed`` times the envelope
    ``exp(-(K - k_peak)² / (2 k_width²))`` of the mode number
    ``K = sqrt(m² + n²)``, and the field is scaled to the root mean square
    ``amplitude`` (1/s) over the interior. The draw is NumPy's, on the host.

    Args:
        grid: The grid.
        amplitude: The root mean square over the interior (1/s).
        k_peak: The mode number of the peak of the spectrum.
        k_width: Its width, in mode numbers.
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
    """
    nx, ny = grid.Nx - 2, grid.Ny - 2
    rng = np.random.default_rng(int(seed))
    m, n = np.arange(1, nx), np.arange(1, ny)
    K = np.hypot(m[None, :], n[:, None])
    envelope = np.exp(-0.5 * ((K - k_peak) / k_width) ** 2)
    coefficients = envelope * rng.standard_normal(K.shape)
    # sin(m pi i / nx) on the points i = 0, ..., nx + 1 of the array.
    sin_x = np.sin(np.pi * np.outer(m, np.arange(nx + 2)) / nx)
    sin_y = np.sin(np.pi * np.outer(n, np.arange(ny + 2)) / ny)
    q = sin_y.T @ coefficients @ sin_x
    rms = np.sqrt(np.mean(q[1:-1, 1:-1] ** 2))
    return jnp.asarray(amplitude * q / rms)


def flat(grid: CartesianCGrid2D) -> _Field:
    """A flat bottom: zero everywhere (m).

    Args:
        grid: The grid.

    Returns:
        The height of the bottom.

    Examples:
        >>> from gridax import CartesianCGrid2D
        >>> flat(CartesianCGrid2D.from_interior(4, 4, 4.0, 4.0)).shape
        (6, 6)
    """
    return jnp.zeros((grid.Ny, grid.Nx))


def gaussian_mountain(
    grid: CartesianCGrid2D,
    *,
    height: float,
    center: tuple[float, float],
    width: float,
) -> _Field:
    """An isolated mountain: ``b = b₀ exp(-|x - x₀|² / (2 s²))`` (m).

    Under water it is a seamount. Args as `gaussian_blob`, with ``height`` its
    peak ``b₀``.

    Args:
        grid: The grid.
        height: ``b₀``, the height of the peak above the bottom (m).
        center: ``(x₀, y₀)`` (m).
        width: ``s`` (m).

    Returns:
        The height of the bottom.

    Examples:
        >>> from gridax import CartesianCGrid2D
        >>> grid = CartesianCGrid2D.from_interior(8, 8, 8.0e5, 8.0e5)
        >>> b = gaussian_mountain(
        ...     grid, height=500.0, center=(4.0e5, 4.0e5), width=1.0e5
        ... )
        >>> float(b.max())
        500.0
    """
    return gaussian_blob(grid, H0=0.0, amplitude=height, center=center, width=width)


def geostrophic_balance(
    h: _Field, f: _Field | float, g: float, grid: CartesianCGrid2D
) -> tuple[_Field, _Field]:
    """The velocity in geostrophic balance with a height on the C-grid.

    ``u = -(g/f) ∂h/∂y`` at U and ``v = (g/f) ∂h/∂x`` at V: gridax takes each
    derivative of ``h`` (at T) to the face across which it differences and
    averages it to the other velocity's points, where ``f`` is averaged too.
    The ghost rings of ``h`` and of each derivative are filled by linear
    extrapolation first, so the edge cells average four values and a height
    linear in space is balanced exactly. Only the interior is returned; the
    ghost ring is zero.

    Args:
        h: The height at T (m).
        f: The Coriolis parameter at T (1/s), a field or a number, nowhere zero.
        g: Gravity (m/s²).
        grid: The grid.

    Returns:
        ``(u, v)`` at U and V.

    Examples:
        >>> from gridax import CartesianCGrid2D
        >>> grid = CartesianCGrid2D.from_interior(8, 8, 8.0e5, 8.0e5)
        >>> h, U, _ = uniform_westerly(grid, H0=100.0, U=0.1, f0=1.0e-4, g=9.81)
        >>> u, v = geostrophic_balance(h, 1.0e-4, 9.81, grid)
        >>> round(float(u[4, 4]), 6), round(float(v[4, 4]), 6)
        (0.1, 0.0)
    """
    ops = GridOps(grid)
    f = fill_ghosts(
        jnp.broadcast_to(jnp.asarray(f, dtype=h.dtype), h.shape),
        grid,
        _LINEAR,
        stagger="T",
    )
    h = fill_ghosts(h, grid, _LINEAR, stagger="T")

    def derivative(axis: str, face: str, other: str) -> _Field:
        across = ops.difference(h, axis=axis, src="T", dst=face)
        across = fill_ghosts(across, grid, _LINEAR, stagger=face)
        return ops.interpolate(across, src=face, dst=other)

    dh_dy = derivative("y", "V", "U")
    dh_dx = derivative("x", "U", "V")
    f_u = ops.interpolate(f, src="T", dst="U")
    f_v = ops.interpolate(f, src="T", dst="V")
    interior = (slice(1, -1), slice(1, -1))
    u = jnp.zeros_like(h).at[interior].set(-g * dh_dy[interior] / f_u[interior])
    v = jnp.zeros_like(h).at[interior].set(g * dh_dx[interior] / f_v[interior])
    return u, v


def add_random_noise(field: ArrayLike, amplitude: float, key: PRNGKeyArray) -> Array:
    """``field`` plus white noise of standard deviation ``amplitude``.

    A small perturbation that sets off an instability.

    Args:
        field: The field.
        amplitude: The standard deviation of the noise, in the field's units.
        key: The JAX random key.

    Returns:
        The perturbed field.

    Examples:
        >>> import jax
        >>> import jax.numpy as jnp
        >>> noisy = add_random_noise(jnp.zeros((64, 64)), 0.1, jax.random.key(0))
        >>> 0.09 < float(noisy.std()) < 0.11
        True
    """
    field = jnp.asarray(field)
    return field + amplitude * jax.random.normal(key, field.shape, field.dtype)
