"""What the ocean models show: sea-surface height and surface velocity (sesmax#296).

Each model's ``"ssh"``, ``"u"`` and ``"v"`` follow the design page's table, sit
on their points with the model's mask, and an altimeter point on land reads
nothing. The QG height goes through the elliptic inversion, so its adjoint is
checked by the dot-product test.
"""

from __future__ import annotations

import equinox as eqx
import gridax
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from geophysix.constants import STANDARD

from sesmax_core.forcing import ConstantForcing
from sesmax_ocean._src.component import COMPONENT
from sesmax_ocean.observables import ocean_observables
from sesmax_ocean.qg import (
    BaroclinicQG,
    BaroclinicQGState,
    BarotropicQG,
    BarotropicQGState,
    ReparameterizedQG,
    SeaLevelQG,
    SeaLevelQGState,
)
from sesmax_ocean.spherical import SphericalQG, SphericalSWM
from sesmax_ocean.swm import (
    MultilayerShallowWater2D,
    MultilayerSW2DState,
    NonlinearShallowWater2D,
    NonlinearSW2DState,
)
from sesmax_testing import Lorenz96


_BOX = {"nx": 8, "ny": 8, "Lx": 8.0e5, "Ly": 8.0e5}
_LAYERS = {"num_layers": 2, "H": (400.0, 600.0), "g_prime": (9.81, 0.025)}


def _field(shape, seed: int = 0) -> jax.Array:
    return jax.random.normal(jax.random.key(seed), shape)


def _island(grid) -> gridax.Mask2D:
    wet = np.zeros(grid.shape, dtype=bool)
    wet[1:-1, 1:-1] = True
    wet[4:6, 4:6] = False
    return gridax.Mask2D.from_mask(wet)


@pytest.mark.slow
def test_the_barotropic_qg_height_is_f0_psi_over_g() -> None:
    with jax.enable_x64(True):
        model = BarotropicQG.create(**_BOX)
        state = model.apply_boundary_conditions(
            BarotropicQGState(potential_vorticity=1.0e-5 * _field(model.grid.shape))
        )
        ssh = ocean_observables(model)["ssh"].read(state)
        expected = (
            model.consts.coriolis_parameter
            * model.diagnose(state).streamfunction
            / STANDARD.standard_gravity
        )
        np.testing.assert_allclose(ssh.data, expected, rtol=1e-12, atol=0.0)
        observables = ocean_observables(model)
        np.testing.assert_array_equal(
            observables["u"].read(state).data, model.diagnose(state).zonal_velocity
        )
        np.testing.assert_array_equal(
            observables["v"].read(state).data, model.diagnose(state).meridional_velocity
        )


@pytest.mark.slow
def test_the_layered_qg_height_reads_the_top_layer_and_its_gravity() -> None:
    with jax.enable_x64(True):
        model = BaroclinicQG.create(**_BOX, **_LAYERS)
        q = 1.0e-5 * _field((2, *model.grid.shape))
        state = model.apply_boundary_conditions(
            BaroclinicQGState(potential_vorticity=q)
        )
        ssh = ocean_observables(model)["ssh"].read(state)
        psi = model.diagnose(state).streamfunction[0]
        expected = model.consts.coriolis_parameter * psi / model.strat.g_prime[0]
        np.testing.assert_allclose(ssh.data, expected, rtol=1e-12, atol=0.0)


def test_the_shallow_water_height_is_h_minus_its_rest() -> None:
    model = NonlinearShallowWater2D.create(**_BOX, mean_depth=100.0)
    h = 100.0 + _field(model.grid.shape)
    state = NonlinearSW2DState(
        thickness=h,
        zonal_velocity=_field(h.shape, 1),
        meridional_velocity=_field(h.shape, 2),
    )
    observables = ocean_observables(model)
    np.testing.assert_allclose(observables["ssh"].read(state).data, h - 100.0)
    np.testing.assert_array_equal(
        observables["u"].read(state).data, state.zonal_velocity
    )
    np.testing.assert_array_equal(
        observables["v"].read(state).data, state.meridional_velocity
    )


def test_the_layered_shallow_water_height_sums_the_layers() -> None:
    model = MultilayerShallowWater2D.create(**_BOX, **_LAYERS)
    shape = (2, *model.grid.shape)
    h = jnp.asarray([400.0, 600.0])[:, None, None] + _field(shape)
    state = MultilayerSW2DState(
        thickness=h,
        zonal_velocity=_field(shape, 1),
        meridional_velocity=_field(shape, 2),
    )
    observables = ocean_observables(model)
    np.testing.assert_allclose(
        observables["ssh"].read(state).data, h.sum(axis=0) - 1000.0, rtol=1e-6
    )
    np.testing.assert_array_equal(
        observables["u"].read(state).data, state.zonal_velocity[0]
    )


def test_the_currents_of_a_sea_level_are_its_slopes() -> None:
    """An eddy of 100 km on nodes 10 km apart, against its derivative."""
    f0, width = 9e-5, 1.0e5
    with jax.enable_x64(True):
        model = SeaLevelQG.create(
            nx=60,
            ny=50,
            Lx=6.0e5,
            Ly=5.0e5,
            background=ConstantForcing(jnp.zeros((52, 62))),
            coriolis_parameter=f0,
        )

        def eddy(y, x):
            r2 = (y - 2.5e5) ** 2 + (x - 3.0e5) ** 2
            return 0.3 * jnp.exp(-0.5 * r2 / width**2)

        def nodes(at):
            axes = [model.grid.coords(axis, at=at) for axis in ("y", "x")]
            return jnp.meshgrid(*axes, indexing="ij")

        state = SeaLevelQGState(sea_level=eddy(*nodes("T")))
        shown = {
            name: each.read(state) for name, each in ocean_observables(model).items()
        }
        np.testing.assert_array_equal(shown["ssh"].data, state.sea_level)
        factor = STANDARD.standard_gravity / f0
        for name, axis, sign in (("u", 0, -1.0), ("v", 1, 1.0)):
            here = nodes(shown[name].loc)
            slope = -(here[axis] - (2.5e5, 3.0e5)[axis]) / width**2 * eddy(*here)
            # up to the open edges, but for the faces beyond the ghost nodes
            faces = np.s_[:-1, :-1]
            np.testing.assert_allclose(
                shown[name].data[faces], (sign * factor * slope)[faces], atol=2e-4
            )
        assert float(jnp.abs(shown["u"].data).max()) > 0.1


#: The point of each observable: the height at T, the shallow-water velocities
#: on their faces, the Cartesian QG velocities where ``diagnose`` computes them.
POINTS = {
    "qg": {"ssh": "T", "u": "V", "v": "U"},
    "other": {"ssh": "T", "u": "U", "v": "V"},
}


@pytest.mark.parametrize(
    ("build", "kind"),
    [
        (lambda m: BarotropicQG.create(**_BOX, mask=m), "qg"),
        (lambda m: NonlinearShallowWater2D.create(**_BOX, mask=m), "other"),
        pytest.param(
            lambda m: BaroclinicQG.create(**_BOX, **_LAYERS, mask=m),
            "qg",
            marks=pytest.mark.slow,
        ),
        pytest.param(
            lambda m: MultilayerShallowWater2D.create(**_BOX, **_LAYERS, mask=m),
            "other",
            marks=pytest.mark.slow,
        ),
        pytest.param(
            lambda m: ReparameterizedQG.create(**_BOX, **_LAYERS, mask=m),
            "other",
            marks=pytest.mark.slow,
        ),
    ],
)
def test_each_field_carries_its_point_and_the_models_mask(build, kind) -> None:
    grid = gridax.CartesianCGrid2D.from_interior(8, 8, 8.0e5, 8.0e5)
    mask = _island(grid)
    model = build(mask)
    observables = ocean_observables(model)
    assert set(observables) == {"ssh", "u", "v"}
    for name, observable in observables.items():
        assert observable.mask is mask
        located = jax.eval_shape(observable.read, _zero_state(model))
        assert located.loc == POINTS[kind][name]
        assert located.dims == ("y", "x")


def _zero_state(model):
    shape = model.grid.shape
    if isinstance(model, BarotropicQG):
        return BarotropicQGState(potential_vorticity=jnp.zeros(shape))
    if isinstance(model, BaroclinicQG):
        return BaroclinicQGState(potential_vorticity=jnp.zeros((2, *shape)))
    if isinstance(model, NonlinearShallowWater2D):
        zeros = jnp.zeros(shape)
        return NonlinearSW2DState(
            thickness=zeros + 100.0, zonal_velocity=zeros, meridional_velocity=zeros
        )
    zeros = jnp.zeros((2, *shape))
    return MultilayerSW2DState(
        thickness=zeros + 500.0, zonal_velocity=zeros, meridional_velocity=zeros
    )


@pytest.mark.slow
@pytest.mark.parametrize("model_class", [SphericalQG, SphericalSWM])
def test_the_spherical_models_show_a_height_and_a_velocity(model_class) -> None:
    observables = ocean_observables(model_class.create(nx=8, ny=6))
    assert set(observables) == {"ssh", "u", "v"}


def test_the_component_registers_them_and_another_model_shows_nothing() -> None:
    assert COMPONENT.observables is ocean_observables
    assert ocean_observables(Lorenz96.create(F=8.0)) == {}


@pytest.mark.slow
def test_an_altimeter_point_on_land_reads_nothing() -> None:
    problem = pytest.importorskip("sesmax_experiment.problem")
    with jax.enable_x64(True):
        grid = gridax.CartesianCGrid2D.from_interior(8, 8, 8.0e5, 8.0e5)
        mask = _island(grid)
        model = NonlinearShallowWater2D.create(**_BOX, mean_depth=100.0, mask=mask)
        x, y = grid.coords("x", at="T"), grid.coords("y", at="T")
        # (y, x): open sea, and the middle of the island (cells 4 and 5)
        places = jnp.array(
            [
                [float(y[2]), float(x[2])],
                [0.5 * float(y[4] + y[5]), 0.5 * float(x[4] + x[5])],
            ]
        )
        observations = problem.PointObservations(
            values=jnp.zeros(2),
            std=1.0,
            coords=places,
            times=jnp.full(2, 1.5),
            valid=jnp.ones(2, bool),
            observable="ssh",
        )
        window = problem.TimeWindow(dt=1.0, n_steps=2)
        reading = problem.observation_operator(observations, model, window)
        h = 100.0 + _field(grid.shape)
        state = NonlinearSW2DState(
            thickness=h,
            zonal_velocity=jnp.zeros_like(h),
            meridional_velocity=jnp.zeros_like(h),
        )
        stacked = jax.tree_util.tree_map(lambda a: jnp.stack([a, a]), state)
        weight = reading.weight(state)
        assert weight.tolist() == [True, False]
        values = reading(stacked)
        assert bool(jnp.isfinite(values[0])) and bool(jnp.isnan(values[1]))


@pytest.mark.slow
def test_the_adjoint_of_the_qg_height_passes_the_dot_product_test() -> None:
    with jax.enable_x64(True):
        model = BarotropicQG.create(**_BOX)
        read = ocean_observables(model)["ssh"].read

        def ssh(q: jax.Array) -> jax.Array:
            return read(BarotropicQGState(potential_vorticity=q)).data

        q = 1.0e-5 * _field(model.grid.shape)
        dq = _field(q.shape, 1)
        dy = _field(q.shape, 2)
        _, forward = jax.jvp(ssh, (q,), (dq,))
        _, pullback = jax.vjp(ssh, q)
        (backward,) = pullback(dy)
        lhs, rhs = jnp.vdot(forward, dy), jnp.vdot(dq, backward)
        # Both sides are sums of the same products in another order: round-off.
        assert float(lhs) == pytest.approx(float(rhs), rel=1e-10)


def test_a_prior_on_f0_or_h0_reads_as_the_plain_model() -> None:
    # A prior on a leaf wraps it in a paramax.AbstractUnwrappable, which the
    # observables must unwrap before f psi / g or sum h - H0.
    from sesmax_param import Gaussian, with_prior

    qg = BarotropicQG.create(**_BOX)
    state = qg.apply_boundary_conditions(
        BarotropicQGState(potential_vorticity=1.0e-5 * _field(qg.grid.shape))
    )
    f0 = qg.consts.coriolis_parameter
    wrapped = eqx.tree_at(
        lambda m: m.consts.coriolis_parameter,
        qg,
        with_prior(f0, Gaussian(f0, 0.1 * f0)),
    )
    np.testing.assert_array_equal(
        ocean_observables(wrapped)["ssh"].read(state).data,
        ocean_observables(qg)["ssh"].read(state).data,
    )

    swm = NonlinearShallowWater2D.create(**_BOX, mean_depth=100.0)
    shape = swm.grid.shape
    sw_state = NonlinearSW2DState(
        thickness=101.0 + _field(shape),
        zonal_velocity=_field(shape, 1),
        meridional_velocity=_field(shape, 2),
    )
    wrapped = eqx.tree_at(
        lambda m: m.consts.mean_depth, swm, with_prior(100.0, Gaussian(100.0, 10.0))
    )
    np.testing.assert_array_equal(
        ocean_observables(wrapped)["ssh"].read(sw_state).data,
        ocean_observables(swm)["ssh"].read(sw_state).data,
    )
