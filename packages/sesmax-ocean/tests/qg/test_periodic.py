"""The layered QG model in a box that wraps around, on a steady current."""

from __future__ import annotations

from typing import Any

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gauss_flows_maps.reparam import Reparametrised

from sesmax_ocean.errors import ConfigurationError
from sesmax_ocean.observables import ocean_observables
from sesmax_ocean.qg import PeriodicBaroclinicQG


NX, NY = 24, 20
SIDE = 4.0e4  # between two nodes (m)
BOX = {"nx": NX, "ny": NY, "Lx": NX * SIDE, "Ly": NY * SIDE}
H = (500.0, 1500.0)
G_PRIME = (9.81, 0.02)
F0, BETA = 1.0e-4, 1.6e-11
DAY = 86400.0
#: The shear below which two layers are stable: Γ₂ = β − f₀² U / (g′ H₂) = 0.
CRITICAL = BETA * G_PRIME[1] * H[1] / F0**2


@pytest.fixture(autouse=True)
def _float64() -> Any:
    with jax.enable_x64(True):
        yield


def _model(current: Any = None, **kw: Any) -> PeriodicBaroclinicQG:
    settings = {"coriolis_parameter": F0, "coriolis_gradient": BETA, **BOX, **kw}
    return PeriodicBaroclinicQG.create(
        H=H, g_prime=G_PRIME, background_current=current, **settings
    )


def _flow(seed: int = 0, speed: float = 0.2) -> np.ndarray:
    """A random ψ of large waves in each layer, with velocities near ``speed``."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:NY, :NX]
    psi = np.zeros((2, NY, NX))
    for m in range(-3, 4):
        for n in range(4):
            phase = 2 * np.pi * (m * x / NX + n * y / NY)
            a, b = rng.normal(size=(2, 2, 1, 1))
            psi += a * np.cos(phase) + b * np.sin(phase)
    slope = np.gradient(psi, SIDE, axis=-1).std()
    psi = psi - psi.mean(axis=(1, 2), keepdims=True)
    return speed * psi / slope


def _stretching() -> np.ndarray:
    """f₀² A of two layers, written out."""
    top, inner = F0**2 / G_PRIME[0], F0**2 / G_PRIME[1]
    return np.array(
        [[(top + inner) / H[0], -inner / H[0]], [-inner / H[1], inner / H[1]]]
    )


def _theory(current: tuple[float, float], **friction: float) -> np.ndarray:
    """The matrix M of dq̂/dt = M q̂ of the linear equations, per wavenumber."""
    kx = 2 * np.pi * np.fft.fftfreq(NX, SIDE)
    ky = 2 * np.pi * np.fft.fftfreq(NY, SIDE)
    stretching, flow = _stretching(), np.array(current)
    gradient = BETA + stretching @ flow
    out = np.zeros((NY, NX, 2, 2), dtype=complex)
    for j, i in np.ndindex(NY, NX):
        if i == j == 0:
            # the mean moves no water, and only the relaxation reads it
            out[j, i] = -friction.get("relaxation", 0.0) * np.eye(2)
            continue
        square = kx[i] ** 2 + ky[j] ** 2
        inverse = np.linalg.inv(-(square * np.eye(2) + stretching))
        advection = -1j * kx[i] * (np.diag(flow) + np.diag(gradient) @ inverse)
        bottom = np.diag([0.0, friction.get("bottom_drag", 0.0) * square]) @ inverse
        damping = (
            friction.get("relaxation", 0.0)
            + friction.get("lateral_viscosity", 0.0) * square
            + friction.get("hyperviscosity", 0.0) * square**2
        )
        out[j, i] = advection + bottom - damping * np.eye(2)
    return out


def _response(model: PeriodicBaroclinicQG) -> np.ndarray:
    """The same matrix read from the model, by an impulse in each layer."""
    columns = []
    for layer in range(2):
        impulse = jnp.zeros((2, NY, NX)).at[layer, 0, 0].set(1.0)
        state = eqx.tree_at(
            lambda s: s.potential_vorticity,
            model.state_of(jnp.zeros_like(impulse)),
            impulse,
        )
        tendency = model.vector_field(0.0, state).potential_vorticity
        columns.append(np.fft.fft2(np.asarray(tendency)))
    return np.moveaxis(np.array(columns), (0, 1), (3, 2))


def _run(model: PeriodicBaroclinicQG, psi: Any, days: float, steps: int) -> Any:
    end = days * DAY
    solution = model.integrate(
        model.state_of(psi),
        0.0,
        end,
        end / steps,
        solver=dfx.Dopri5(),
        stepsize_controller=dfx.ConstantStepSize(),
    )
    return jax.tree.map(lambda leaf: leaf[-1], solution.ys)


def test_the_inversion_undoes_the_vorticity() -> None:
    model = _model()
    psi = _flow()
    y, x = np.mgrid[:NY, :NX] * SIDE
    # and the vorticity itself, of a wave of the top layer, by hand
    k, m = 4 * np.pi / BOX["Lx"], 2 * np.pi / BOX["Ly"]
    wave = np.sin(k * x + m * y)
    q = model.state_of(np.stack([wave, 0 * wave])).potential_vorticity
    stretching = _stretching()
    top = -(k**2 + m**2 + stretching[0, 0]) * wave
    expected = np.stack([top, -stretching[1, 0] * wave])
    np.testing.assert_allclose(q, expected, atol=1e-12 * np.abs(expected).max())
    recovered = model.diagnose(model.state_of(psi + 7.0)).streamfunction
    np.testing.assert_allclose(recovered, psi, atol=1e-11 * np.abs(psi).max())


@pytest.mark.parametrize("current", [(0.0, 0.0), (0.3, 0.05), (-0.1, 0.1)])
def test_each_wave_follows_the_linear_equations(current: tuple[float, float]) -> None:
    """Every term but the Jacobian, against matrices written out by hand."""
    friction = {
        "bottom_drag": 2e-6,
        "relaxation": 3e-7,
        "lateral_viscosity": 400.0,
        "hyperviscosity": 5e11,
    }
    model = _model(current, nonlinear=False, **friction)
    # the shortest wave of an even number of nodes has no derivative of its own
    kept = np.ix_(np.arange(NY) != NY // 2, np.arange(NX) != NX // 2)
    measured = _response(model)[kept]
    expected = _theory(current, **friction)[kept]
    for name in friction:
        # each of the four frictions is large enough to be seen
        without = _theory(current, **{**friction, name: 0.0})[kept]
        assert np.abs(without - expected).max() > 1e-6 * np.abs(expected).max()
    np.testing.assert_allclose(measured, expected, atol=1e-11 * np.abs(expected).max())


@pytest.mark.parametrize("speed", [0.0, 0.15])
def test_a_wave_moves_at_the_speed_of_one_layer(speed: float) -> None:
    """ω / κ_x = U − (β + F U) / (κ² + F), with F = f₀² / (g H), over twenty days."""
    depth, gravity = 800.0, 0.02
    model = PeriodicBaroclinicQG.create(
        **BOX,
        H=(depth,),
        g_prime=(gravity,),
        background_current=(speed,),
        coriolis_parameter=F0,
        coriolis_gradient=BETA,
    )
    y, x = np.mgrid[:NY, :NX] * SIDE
    k, m = 4 * np.pi / BOX["Lx"], 2 * np.pi / BOX["Ly"]
    stretching = F0**2 / (gravity * depth)
    phase_speed = speed - (BETA + stretching * speed) / (k**2 + m**2 + stretching)
    start = np.cos(k * x + m * y)[None]
    end = model.diagnose(_run(model, start, 20.0, 80)).streamfunction
    expected = np.cos(k * (x - phase_speed * 20 * DAY) + m * y)[None]
    # it has gone far enough for the test to say something
    assert abs(k * phase_speed * 20 * DAY) > 0.3
    np.testing.assert_allclose(end, expected, atol=1e-6)


def test_sheared_layers_grow_at_the_rate_of_the_linear_theory() -> None:
    current = (0.3, 0.0)
    rates, vectors = np.linalg.eig(_theory(current))
    grown = np.where(np.abs(rates.real) == rates.real.max())
    j, i, mode = (int(index[0]) for index in grown)
    rate = rates[j, i, mode]
    # e-folds within a month, and is short of the waves that are dropped
    assert rate.real > 1 / (30 * DAY)
    y, x = np.mgrid[:NY, :NX]
    phase = np.exp(2j * np.pi * (i * x / NX + j * y / NY))
    q = 1e-12 * np.real(vectors[j, i, :, mode][:, None, None] * phase)
    model = _model(current)
    psi = model._invert_pv(jnp.asarray(q))
    days = 20.0
    end = _run(model, psi, days, 80).potential_vorticity
    factor = np.exp(rate * days * DAY)
    expected = 1e-12 * np.real(factor * vectors[j, i, :, mode][:, None, None] * phase)
    np.testing.assert_allclose(end, expected, atol=1e-5 * np.abs(expected).max())


def test_nothing_grows_below_the_critical_shear() -> None:
    """Both Γₖ are positive there, so no wave can take energy from the current."""

    def rates(shear: float) -> np.ndarray:
        return np.linalg.eigvals(_response(_model((shear, 0.0), nonlinear=False)))

    below, above = rates(0.95 * CRITICAL), rates(3.0 * CRITICAL)
    assert below.real.max() < 1e-10 * np.abs(below).max()
    assert above.real.max() > 1e-3 * np.abs(above).max()


@pytest.mark.parametrize("beta", [0.0, BETA])
def test_energy_and_enstrophy_hold_to_the_time_step(beta: float) -> None:
    """Σₖ Hₖ of each for any β, and the enstrophy of a single layer without β."""
    model = _model(coriolis_gradient=beta)
    psi = _flow()

    def invariants(state: Any) -> np.ndarray:
        q = np.asarray(state.potential_vorticity)
        flow = np.asarray(model.diagnose(state).streamfunction)
        energy = np.array(H) @ np.sum(flow * q, axis=(1, 2))
        enstrophy = np.sum(q**2, axis=(1, 2))
        single = enstrophy if beta == 0.0 else []
        return np.array([energy, np.array(H) @ enstrophy, *single])

    before = model.state_of(psi)
    start = invariants(model.apply_boundary_conditions(before))
    ends = [_run(model, psi, 10.0, steps) for steps in (80, 160)]
    change = ends[0].potential_vorticity - before.potential_vorticity
    assert jnp.abs(change).max() > 0.3 * jnp.abs(before.potential_vorticity).max()
    drifts = [np.abs(invariants(end) / start - 1).max() for end in ends]
    # the steps are of order 5, so half the step leaves at most 1/16 of the drift
    assert drifts[0] < 1e-4
    assert drifts[1] < drifts[0] / 16


def test_a_constrained_parameter_works_as_its_value() -> None:
    current = Reparametrised("softplus").parameter(jnp.array([0.25, 0.1]))
    constrained, plain = _model(current), _model((0.25, 0.1))
    np.testing.assert_allclose(
        constrained.background_gradient, plain.background_gradient, rtol=1e-12
    )
    f0 = Reparametrised("softplus").parameter(jnp.asarray(F0))
    constrained = eqx.tree_at(lambda m: m.consts.coriolis_parameter, constrained, f0)
    state, expected = constrained.state_of(_flow()), plain.state_of(_flow())
    np.testing.assert_allclose(
        constrained.vector_field(0.0, state).potential_vorticity,
        plain.vector_field(0.0, expected).potential_vorticity,
        atol=1e-18,
    )


def test_a_shifted_start_gives_a_shifted_run() -> None:
    model = _model((0.2, 0.0), bottom_drag=1e-7, hyperviscosity=1e10)
    psi = _flow()
    shift = {"shift": (3, -5), "axis": (1, 2)}
    end = _run(model, psi, 5.0, 40).potential_vorticity
    shifted = _run(model, np.roll(psi, **shift), 5.0, 40).potential_vorticity
    np.testing.assert_allclose(
        shifted, np.roll(end, **shift), atol=1e-10 * np.abs(np.asarray(end)).max()
    )


def test_the_gradient_of_a_run_matches_differences() -> None:
    model = _model((0.2, 0.0), bottom_drag=1e-7, relaxation=1e-8, hyperviscosity=1e10)
    psi = _flow()

    def cost(factors: jax.Array) -> jax.Array:
        """The top layer after two days, each number of the model times a factor."""

        def numbers(m: PeriodicBaroclinicQG) -> tuple[Any, ...]:
            return (
                m.params.background_current,
                m.params.bottom_drag,
                m.params.relaxation,
                m.params.hyperviscosity,
                m.consts.coriolis_parameter,
                m.consts.coriolis_gradient,
            )

        scaled = tuple(f * n for f, n in zip(factors, numbers(model), strict=True))
        changed = eqx.tree_at(numbers, model, scaled)
        end = _run(changed, psi * factors[0], 2.0, 8)
        return 1e10 * jnp.mean(end.potential_vorticity[0] ** 2)

    ones = jnp.ones(6)
    gradient = np.asarray(jax.grad(cost)(ones))
    step = 1e-4
    value = jax.jit(cost)
    differences = np.array(
        [
            (value(ones.at[n].add(step)) - value(ones.at[n].add(-step))) / (2 * step)
            for n in range(6)
        ]
    )
    assert np.all(np.isfinite(gradient)) and np.all(gradient != 0.0)
    np.testing.assert_allclose(gradient, differences, rtol=1e-4, atol=1e-7)


def test_the_observables_go_round_the_box() -> None:
    model = _model((0.2, 0.0))
    state = model.state_of(_flow())
    shown = ocean_observables(model)
    flow = model.diagnose(state)
    for name, field in {
        "ssh": F0 / G_PRIME[0] * flow.streamfunction[0],
        "u": flow.zonal_velocity[0],
        "v": flow.meridional_velocity[0],
    }.items():
        read = shown[name].read(state)
        # x and y of a T-point, 0 … L with both ends
        np.testing.assert_allclose(
            shown[name].grid.coords("x", at=read.loc), SIDE * np.arange(NX + 1)
        )
        np.testing.assert_allclose(
            shown[name].grid.coords("y", at=read.loc), SIDE * np.arange(NY + 1)
        )
        np.testing.assert_array_equal(read.data[:-1, :-1], field)
        np.testing.assert_array_equal(read.data[-1], read.data[0])
        np.testing.assert_array_equal(read.data[:, -1], read.data[:, 0])


@pytest.mark.parametrize(
    "settings",
    [{"g_prime": (9.81,)}, {"background_current": (0.1,)}],
)
def test_the_layers_must_agree(settings: dict[str, Any]) -> None:
    with pytest.raises(ConfigurationError):
        PeriodicBaroclinicQG.create(nx=8, ny=8, **settings)


def test_a_flow_of_another_shape_is_refused() -> None:
    with pytest.raises(ConfigurationError, match="streamfunction"):
        _model().state_of(jnp.zeros((2, NY + 1, NX)))
