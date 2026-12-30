"""`BaroclinicQG` with a Coriolis parameter and a stratification that vary."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gridax import Mask2D
from gridax.schemes import Upwind

from sesmax_core.component import AssertionFailedError
from sesmax_ocean.errors import ConfigurationError
from sesmax_ocean.qg import (
    BackscatterQG,
    BaroclinicQG,
    BaroclinicQGState,
    OpenBaroclinicQG,
    spectral_energy_budget,
)
from sesmax_ocean.regrid import regrid_state
from sesmax_ocean.resolution import check_deformation_radius, check_munk_width


LENGTH = 1e6
F0 = 9.375e-5


@pytest.fixture(autouse=True)
def _float64() -> Any:
    with jax.enable_x64(True):
        yield


def _box(n: int, **changes: Any) -> BaroclinicQG:
    return BaroclinicQG.create(nx=n, ny=n, Lx=LENGTH, Ly=LENGTH, **changes)


def _nodes(n: int) -> tuple[np.ndarray, np.ndarray]:
    y, x = np.mgrid[: n + 2, : n + 2] * (LENGTH / n)
    return x, y


def _coast(n: int) -> Mask2D:
    cells = np.pad(np.ones((n, n)), 1)
    cells[1 : n // 4, 1 : n // 3] = 0.0
    return Mask2D.from_mask(cells)


def _coriolis(y: Any) -> Any:
    return 7e-5 + 3e-5 * y / LENGTH + 1e-5 * (y / LENGTH) ** 2


def _speed(x: Any, y: Any) -> Any:
    return 2.5 - 0.8 * y / LENGTH + 0.3 * jnp.cos(jnp.pi * x / LENGTH)


def _flow(x: Any, y: Any) -> list[Any]:
    """ψ of three layers, zero on the walls."""
    x, y = jnp.pi * x / LENGTH, jnp.pi * y / LENGTH
    return [
        3e4 * jnp.sin(x) * jnp.sin(2.0 * y),
        2e4 * jnp.sin(2.0 * x) * jnp.sin(y),
        1e4 * jnp.sin(x) * jnp.sin(y),
    ]


def _state(q: Any) -> BaroclinicQGState:
    return BaroclinicQGState(potential_vorticity=jnp.asarray(q))


@pytest.mark.parametrize("scheme", [None, Upwind(3)])
def test_even_maps_give_the_tendency_of_the_numbers(scheme: Any) -> None:
    """With a coast, friction on it, wind, drag and the volume of the layers kept."""
    n = 24
    settings = {
        "scheme": scheme,
        "mask": _coast(n),
        "slip": 0.5,
        "wind_amplitude": 1e-9,
        "bottom_drag": 1e-7,
        "lateral_viscosity": 100.0,
    }
    numbers = _box(n, **settings)
    speed = float(numbers.modal.eigenvalues[1] ** -0.5)
    even = numbers.with_maps(wave_speed=np.full(numbers.grid.shape, speed))
    x, y = _nodes(n)
    state = numbers.apply_boundary_conditions(_state(1e-10 * jnp.stack(_flow(x, y))))
    one, other = (
        eqx.filter_jit(model.vector_field)(0.0, state).potential_vorticity
        for model in (numbers, even)
    )
    inside = (slice(None), slice(1, -2), slice(1, -2))
    np.testing.assert_allclose(
        other[inside], one[inside], atol=1e-3 * np.abs(one[inside]).max()
    )


def _exact_tendency(model: BaroclinicQG) -> Callable[..., Any]:
    """The right-hand side of the docstring of `with_maps`, by automatic derivatives."""
    speed = model.modal.eigenvalues[1] ** -0.5
    outer = model.modal.eigenvalues.at[1:].set(0.0)
    inner = model.modal.eigenvalues.at[0].set(0.0)

    def slope(function: Any) -> Any:
        return jax.grad(function, argnums=(0, 1))

    def jacobian(first: Any, second: Any) -> Any:
        def at(x: Any, y: Any) -> Any:
            (a_x, a_y), (b_x, b_y) = slope(first)(x, y), slope(second)(x, y)
            return a_x * b_y - a_y * b_x

        return at

    def laplacian(function: Any) -> Any:
        return lambda x, y: jnp.trace(
            jnp.stack([jnp.stack(row) for row in jax.hessian(function, (0, 1))(x, y)])
        )

    layers = [lambda x, y, k=k: _flow(x, y)[k] for k in range(3)]

    def at(x: Any, y: Any) -> Any:
        f = _coriolis(y)
        # S = f² (A₀ + A₁ c̄² / c²), with A₀ of the external mode
        parts = [
            model.modal.Cm2l @ jnp.diag(part) @ model.modal.Cl2m
            for part in (outer, inner)
        ]
        stretching = f**2 * (parts[0] + parts[1] * (speed / _speed(x, y)) ** 2)
        out = []
        for k, psi in enumerate(layers):
            relative = jacobian(psi, laplacian(psi))(x, y)
            exchange = sum(
                stretching[k, j] * jacobian(psi, layers[j])(x, y) for j in range(3)
            )
            planetary = jacobian(psi, lambda x, y: _coriolis(y))(x, y)
            out.append(-F0 / f * (relative - exchange) - planetary)
        bottom = laplacian(layers[-1])(x, y)
        out[-1] = out[-1] - model.params.bottom_drag * bottom
        # the double gyre of `create`, on the top layer
        wind = -jnp.sin(2.0 * jnp.pi * y / LENGTH) * model.params.wind_amplitude
        out[0] = out[0] + f / F0 * wind / model.strat.H[0]
        q = jnp.stack([laplacian(psi)(x, y) for psi in layers])
        return jnp.stack(out), q - stretching @ jnp.stack(_flow(x, y))

    return jax.jit(jax.vmap(jax.vmap(at, out_axes=1), out_axes=1))


@pytest.mark.slow
def test_the_tendency_converges_to_the_equation() -> None:
    """At second order, for a flow in three layers over sloping maps."""

    def errors(n: int) -> tuple[float, float]:
        plain = _box(
            n,
            scheme=None,
            keep_volume=False,
            wind_amplitude=1e-9,
            bottom_drag=1e-6,
            coriolis_parameter=F0,
        )
        x, y = (jnp.asarray(axis) for axis in _nodes(n))
        model = plain.with_maps(
            coriolis_parameter=_coriolis(y[:, 0]), wave_speed=_speed(x, y)
        )
        exact, q = _exact_tendency(plain)(x, y)
        found = eqx.filter_jit(model.vector_field)(0.0, _state(q)).potential_vorticity
        psi = eqx.filter_jit(model.diagnose)(_state(q)).streamfunction
        inside = (slice(None), slice(2, -3), slice(2, -3))
        flow = jnp.stack(_flow(x, y))
        return (
            float(jnp.abs(found - exact)[inside].max() / jnp.abs(exact[inside]).max()),
            float(jnp.abs(psi - flow)[inside].max() / jnp.abs(flow).max()),
        )

    coarse, fine = errors(20), errors(40)
    assert max(fine) < 0.03
    np.testing.assert_allclose(np.divide(coarse, fine), 4.0, rtol=0.2)


def _mapped(n: int, **changes: Any) -> BaroclinicQG:
    x, y = _nodes(n)
    return _box(n, **changes).with_maps(
        coriolis_parameter=_coriolis(y[:, 0]), wave_speed=np.asarray(_speed(x, y))
    )


def test_the_layers_keep_their_volume() -> None:
    """The thickness of a layer goes with (A ψ)ₖ of the place, over both waters."""
    n = 24
    cells = np.pad(np.ones((n, n)), 1)
    cells[:, 10] = 0.0
    model = _mapped(n, mask=Mask2D.from_mask(cells), slip=0.6)
    x, y = _nodes(n)
    q = model.apply_boundary_conditions(_state(1e-10 * jnp.stack(_flow(x, y))))
    psi = model.diagnose(q).streamfunction
    # f² (A ψ)ₖ / f², that is Hₖ − hₖ over f₀ Hₖ
    thickness = model._screened(psi) * model.maps.speed_factor**2
    left = np.asarray(model.waters.integral(thickness))
    all_of_it = np.asarray(model.waters.integral(jnp.abs(thickness)))
    assert left.shape == (3, 2)
    assert np.abs(left).max() < 1e-12 * all_of_it.max()


def test_sheared_currents_across_a_front_of_the_wave_speed_stay() -> None:
    """Straight currents of two speeds, over a c that halves in 30 km of longitude."""
    n = 32
    x, y = _nodes(n)
    speed = 2.25 + 0.75 * np.tanh((x - 5e5) / 1.5e4)
    box = _box(n, scheme=Upwind(3), keep_volume=False, coriolis_gradient=0.0)
    psi = -np.array([0.5, 0.2, 0.05])[:, None, None] * y
    model = OpenBaroclinicQG.around(box.with_maps(wave_speed=speed), psi)
    tendency = model.vector_field(0.0, _state(np.zeros((3, *box.grid.shape))))
    # over f₀² (ψ₁ − ψ₂) / L_d² of a kilometre a day, what one front would make
    scale = 0.5 * 0.3 * LENGTH * float(model.maps.screening.max()) / 1e5
    assert np.abs(tendency.potential_vorticity).max() < 1e-6 * scale


def test_an_open_box_starts_from_any_flow() -> None:
    n = 24
    x, y = _nodes(n)
    mapped = _mapped(n, keep_volume=False)
    reference = 1e4 * jnp.stack([jnp.asarray(-y / LENGTH * k) for k in (3, 2, 1)])
    model = OpenBaroclinicQG.around(mapped, reference)
    flow = reference + jnp.stack(_flow(x, y))
    found = model.diagnose(model.state_of(flow)).streamfunction
    nodes = (slice(None), slice(None, -1), slice(None, -1))
    np.testing.assert_allclose(found[nodes], flow[nodes], atol=1e-4 * 3e4)


def test_the_current_is_the_pressure_over_f() -> None:
    n = 24
    x, y = _nodes(n)
    model = _mapped(n, keep_volume=False)
    state = _state(1e-10 * jnp.stack(_flow(x, y)))
    seen = model.diagnose(state)
    f = _coriolis(y[:, 0])[:, None]
    # from the node 2 … to the next one to the east
    slope = np.diff(seen.streamfunction, axis=-1) * n / LENGTH
    inside = (slice(None), slice(2, -3), slice(2, 20))
    np.testing.assert_allclose(
        seen.meridional_velocity[inside], (F0 / f * slope)[inside], rtol=1e-10
    )


def test_what_takes_no_maps_refuses_them() -> None:
    n = 8
    plain, mapped = _box(n), _box(n).with_maps(wave_speed=2.0)
    rest = _state(np.zeros((3, *plain.grid.shape)))
    seabed = _box(n, seabed=np.zeros(plain.grid.shape))
    opened = OpenBaroclinicQG.around(plain, rest.potential_vorticity)
    with pytest.raises(ConfigurationError, match="seabed"):
        seabed.with_maps(wave_speed=2.0)
    with pytest.raises(ConfigurationError, match="OpenBaroclinicQG"):
        opened.with_maps(wave_speed=2.0)
    with pytest.raises(ConfigurationError, match="one call"):
        mapped.with_maps(coriolis_parameter=F0)
    with pytest.raises(ConfigurationError, match="maps"):
        BackscatterQG.around(mapped)
    with pytest.raises(ConfigurationError, match="maps"):
        spectral_energy_budget(mapped, rest)
    with pytest.raises(ConfigurationError, match="maps"):
        OpenBaroclinicQG.around(
            mapped, rest.potential_vorticity, deep_current=(0.1, 0.0)
        )
    with pytest.raises(ValueError, match="maps"):
        regrid_state(mapped, rest, _box(2 * n))


def test_a_gradient_in_the_state_is_right_and_the_maps_are_constants() -> None:
    n = 16
    x, y = _nodes(n)
    model = _mapped(n, scheme=None, wind_amplitude=1e-9, coriolis_parameter=F0)
    q = 1e-9 * jnp.stack(_flow(x, y))

    @eqx.filter_jit
    @eqx.filter_value_and_grad
    def cost(unknown: tuple[jax.Array, BaroclinicQG]) -> jax.Array:
        size, model = unknown
        state = model.apply_boundary_conditions(_state(size * q))
        return 1e20 * jnp.sum(model.vector_field(0.0, state).potential_vorticity ** 2)

    one, step = jnp.asarray(1.0), 1e-4
    _, (slope, in_model) = cost((one, model))
    above, below = (cost((one + side, model))[0] for side in (step, -step))
    np.testing.assert_allclose(slope, (above - below) / (2.0 * step), rtol=1e-6)
    for leaf in jax.tree.leaves((in_model.maps, in_model.consts, in_model.walls)):
        assert not np.any(leaf)
    assert np.any(in_model.params.wind_amplitude)


def test_the_inversion_is_right_on_stretched_cells() -> None:
    plain = BaroclinicQG.create(nx=16, ny=64, Lx=LENGTH, Ly=LENGTH)
    mapped = plain.with_maps(coriolis_parameter=plain.consts.coriolis_parameter)
    y, x = np.mgrid[: 64 + 2, : 16 + 2]
    wave = np.sin(np.pi * x / 16) * np.sin(2 * np.pi * y / 64)
    q = 1e-6 * jnp.stack([wave, 0.5 * wave, 0.2 * wave])
    expected, found = (
        model.diagnose(model.apply_boundary_conditions(_state(q))).streamfunction
        for model in (plain, mapped)
    )
    np.testing.assert_allclose(found, expected, atol=1e-4 * np.abs(expected).max())


def test_the_resolution_checks_read_the_maps() -> None:
    plain = _box(32, lateral_viscosity=2e4)
    check_deformation_radius(None, plain, n_cells_min=0.5)
    check_munk_width(None, plain, n_cells_min=1.0)
    slow = plain.with_maps(wave_speed=0.1)
    with pytest.raises(AssertionFailedError, match="maps of f and c"):
        check_deformation_radius(None, slow, n_cells_min=0.5)
    steep = plain.with_maps(coriolis_parameter=np.linspace(1e-5, 1e-3, 34))
    with pytest.raises(AssertionFailedError, match="munk"):
        check_munk_width(None, steep, n_cells_min=1.0)
