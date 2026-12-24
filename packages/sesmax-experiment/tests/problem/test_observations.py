"""Observations at places and times, read through h = m ∘ L ∘ o (sesmax#271).

The grid of the design page: 8 by 6 cells of unit size and a ghost ring, so
the centres sit at x = 0 .. 9 and y = 0 .. 7, and land east of x = 5.5 (the
columns from 6 on). A field that is linear in space is read exactly by a
linear plan, which gives the numbers of the issue's table.
"""

from __future__ import annotations

import dataclasses

import diffrax as dfx
import equinox as eqx
import gridax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sesmax_core.component import Observable
from sesmax_core.train import rollout
from sesmax_experiment.problem import (
    Gaussian,
    Observations,
    PointObservations,
    Problem,
    TimeWindow,
    observation_operator,
    track_observations,
)
from sesmax_testing import LinearShallowWater2D, LinearSW2DState


@pytest.fixture(autouse=True, scope="module")
def _float64():
    with jax.enable_x64(True):
        yield


with jax.enable_x64(True):
    GRID = gridax.CartesianCGrid2D.from_interior(8, 6, 8.0, 6.0)
    LAND = gridax.Mask2D.from_mask(jnp.ones(GRID.shape, bool).at[:, 6:].set(False))
    # (y, x): open sea, beside the coast, on land
    PLACES = jnp.array([[3.0, 2.5], [3.0, 5.4], [3.0, 7.5]])
# two saved steps, at t = 1 and t = 2
WINDOW = TimeWindow(dt=1.0, n_steps=2)


def _observable(at: str, mask=None) -> Observable:
    """A state that is the field itself, on point ``at``."""
    return Observable(
        read=lambda s: gridax.CField(s, dims=("y", "x"), loc=at), grid=GRID, mask=mask
    )


def _plane(at: str) -> jnp.ndarray:
    """2x + y on the points ``at``."""
    y, x = jnp.meshgrid(GRID.coords("y", at=at), GRID.coords("x", at=at), indexing="ij")
    return 2.0 * x + y


def _points(observable, places=PLACES, times=None, **kw) -> PointObservations:
    n = places.shape[0]
    return PointObservations(
        values=jnp.zeros(n),
        std=1.0,
        coords=places,
        times=jnp.full(n, 1.5) if times is None else times,
        valid=jnp.ones(n, bool),
        observable=observable,
        **kw,
    )


def _read(observable, field, **kw):
    """The reading of a field that does not change over the window."""
    reading = observation_operator(_points(observable, **kw), None, WINDOW)
    return reading(jnp.stack([field, field])), reading.weight(field)


class TestTheReading:
    @pytest.mark.slow
    def test_a_centre_field_at_three_places(self):
        read, weight = _read(_observable("T"), _plane("T"))
        np.testing.assert_allclose(read, [8.0, 13.8, 18.0], rtol=1e-14)
        assert bool(jnp.all(weight))

    def test_land_is_dropped_and_the_row_renormalised(self):
        read, weight = _read(_observable("T", LAND), _plane("T"))
        np.testing.assert_allclose(read[:2], [8.0, 13.0], rtol=1e-14)
        assert bool(jnp.isnan(read[2]))
        np.testing.assert_array_equal(weight, [True, True, False])

    def test_an_east_face_field_read_with_its_own_coordinates(self):
        read, _ = _read(_observable("U"), _plane("U"))
        np.testing.assert_allclose(read, [8.0, 13.8, 18.0], rtol=1e-14)

    def test_the_same_field_read_with_the_centre_coordinates(self):
        """Half a cell (0.5) times the gradient in x (2) is off by one."""
        read, _ = _read(_observable("T"), _plane("U"))
        np.testing.assert_allclose(read, [9.0, 14.8, 19.0], rtol=1e-14)

    @pytest.mark.slow
    def test_the_adjoint_of_the_reading(self):
        reading = observation_operator(_points(_observable("T", LAND)), None, WINDOW)
        plan = reading._plan(_plane("T"))[0]
        k_field, k_residual = jax.random.split(jax.random.key(0))
        field = jax.random.normal(k_field, (2 * GRID.shape[0] * GRID.shape[1],))
        residual = jax.random.normal(k_residual, (3,))
        # <L f, r> = <f, L^T r>, in float64 rounding
        lhs = jnp.vdot(plan(field), residual)
        rhs = jnp.vdot(field, plan.adjoint(residual))
        assert abs(float(lhs - rhs)) < 1e-12 * float(jnp.abs(lhs))

    @pytest.mark.slow
    def test_three_places_at_three_times_on_four_steps(self):
        window = TimeWindow(dt=0.5, n_steps=4)
        steps = 0.5 * jnp.arange(1.0, 5.0)
        # grows by 10 per unit of time: 2x + y + 10 t
        trajectory = _plane("T")[None] + 10.0 * steps[:, None, None]
        places = jnp.array([[3.0, 2.5], [3.5, 4.0], [2.5, 2.0]])
        times = jnp.array([0.75, 1.0, 1.75])
        reading = observation_operator(
            _points(_observable("T"), places=places, times=times), None, window
        )
        expected = 2.0 * places[:, 1] + places[:, 0] + 10.0 * times
        np.testing.assert_allclose(reading(trajectory), expected, rtol=1e-14)
        gradient = jax.grad(lambda f: jnp.sum(reading(f)))(trajectory)
        assert gradient.size == 320
        # 4 taps (t, x between nodes), 2 (y between), 4 (t, y between)
        assert int(jnp.sum(gradient != 0.0)) == 10

    def test_rounding_to_a_step_is_off_and_the_blend_is_exact(self):
        """The vardax#319 case: a field that grows by 10 per unit of time."""
        window = TimeWindow(dt=0.5, n_steps=4)
        steps = 0.5 * jnp.arange(1.0, 5.0)
        trajectory = jnp.zeros((4, *GRID.shape)) + 10.0 * steps[:, None, None]
        times = jnp.array([0.7, 1.25, 1.25])
        linear = _points(_observable("T"), times=times)
        nearest = dataclasses.replace(linear, in_time="nearest")
        blended = observation_operator(linear, None, window)(trajectory)
        rounded = observation_operator(nearest, None, window)(trajectory)
        np.testing.assert_allclose(blended, 10.0 * times, rtol=1e-14)
        np.testing.assert_allclose(jnp.abs(rounded - blended), [2.0, 2.5, 2.5])

    @pytest.mark.slow
    def test_the_order_in_time(self):
        """Nearest is first order in dt, the linear blend second order.

        On f(t) = sin(t), the largest error over 64 times in the window is
        about dt / 2 |f'| for the nearest step and dt^2 / 8 |f''| for the
        blend, so halving dt halves the first and quarters the second.
        """
        times = jnp.linspace(1.03, 2.97, 64)

        def error(dt: float, in_time: str) -> float:
            window = TimeWindow(dt=dt, n_steps=round(3.0 / dt))
            steps = dt * jnp.arange(1, window.n_steps + 1)
            trajectory = jnp.zeros((window.n_steps, *GRID.shape))
            trajectory = trajectory + jnp.sin(steps)[:, None, None]
            obs = _points(
                _observable("T"),
                places=jnp.tile(PLACES[:1], (64, 1)),
                times=times,
                in_time=in_time,
            )
            read = observation_operator(obs, None, window)(trajectory)
            return float(jnp.max(jnp.abs(read - jnp.sin(times))))

        linear = np.log2(error(0.1, "linear") / error(0.05, "linear"))
        nearest = np.log2(error(0.1, "nearest") / error(0.05, "nearest"))
        assert 1.7 < linear < 2.3
        assert 0.7 < nearest < 1.3

    def test_a_padded_row_carries_no_weight_and_does_not_compile_again(self):
        traces = []

        @eqx.filter_jit
        def misfit(obs, trajectory):
            traces.append(1)
            reading = observation_operator(obs, None, WINDOW)
            weight = reading.weight(trajectory[0])
            return jnp.where(weight, obs.values - reading(trajectory), 0.0)

        observable = _observable("T")
        trajectory = jnp.stack([_plane("T"), _plane("T")])
        full = _points(observable)
        padded = dataclasses.replace(
            full,
            values=jnp.array([1.0, 2.0, 99.0]),
            valid=jnp.array([True, True, False]),
        )
        np.testing.assert_allclose(misfit(full, trajectory), [-8.0, -13.8, -18.0])
        np.testing.assert_allclose(misfit(padded, trajectory), [-7.0, -11.8, 0.0])
        assert len(traces) == 1

    @pytest.mark.parametrize("in_time", ["linear", "nearest"])
    def test_a_window_of_one_step(self, in_time):
        """The step's time is read, a time off it is outside the window."""
        obs = _points(
            _observable("T"), times=jnp.array([1.0, 1.0, 1.5]), in_time=in_time
        )
        reading = observation_operator(obs, None, TimeWindow(dt=1.0, n_steps=1))
        field = _plane("T")
        np.testing.assert_allclose(reading(field[None])[:2], [8.0, 13.8], rtol=1e-14)
        np.testing.assert_array_equal(reading.weight(field), [True, True, False])

    def test_an_instrument_maps_the_values_read(self):
        read, _ = _read(_observable("T"), _plane("T"), instrument=lambda v: 2.0 * v)
        np.testing.assert_allclose(read, [16.0, 27.6, 36.0], rtol=1e-14)

    def test_an_unknown_name_raises(self):
        with pytest.raises(KeyError, match=r"'sst'.*offered"):
            observation_operator(_points("sst"), LinearShallowWater2D.create(), WINDOW)


def _swm_with_land():
    """Linear shallow water on the page's grid, with walls and the land."""
    model = LinearShallowWater2D.create(
        nx=8, ny=6, Lx=8.0, Ly=6.0, g=1.0, f0=0.1, H0=1.0, bc="wall", mask=LAND
    )
    y, x = jnp.meshgrid(
        GRID.coords("y", at="T"), GRID.coords("x", at="T"), indexing="ij"
    )
    h = 0.1 * jnp.exp(-((x - 3.0) ** 2 + (y - 3.0) ** 2) / 2.0) * LAND.wet(at="T")
    zeros = jnp.zeros(GRID.shape)
    return model, LinearSW2DState(h=h, u=zeros, v=zeros)


class TestOnAModelWithLand:
    WINDOW = TimeWindow(dt=0.1, n_steps=4)

    def _track(self, name="ssh"):
        return _points(
            name,
            places=jnp.array([[3.0, 2.5], [3.0, 5.4], [3.0, 7.5], [4.2, 3.3]]),
            times=jnp.array([0.15, 0.25, 0.3, 0.35]),
        )

    @pytest.mark.slow
    def test_the_dot_product_test_of_the_whole_operator(self):
        model, state = _swm_with_land()
        reading = observation_operator(self._track(), model, self.WINDOW)

        def h(height):
            states = rollout(
                model,
                dataclasses.replace(state, h=height),
                dt=self.WINDOW.dt,
                n_steps=self.WINDOW.n_steps,
                adjoint=dfx.DirectAdjoint(),
            )
            return jnp.nan_to_num(reading(states))

        k_v, k_w = jax.random.split(jax.random.key(1))
        v = jax.random.normal(k_v, state.h.shape) * LAND.wet(at="T")
        w = jax.random.normal(k_w, (4,))
        _, jv = jax.jvp(h, (state.h,), (v,))
        _, pullback = jax.vjp(h, state.h)
        (jtw,) = pullback(w)
        lhs, rhs = jnp.vdot(jv, w), jnp.vdot(v, jtw)
        assert bool(jnp.isfinite(lhs))
        assert abs(float(lhs - rhs)) < 1e-12 * float(jnp.abs(lhs))
        # the row on land has no weight and no gradient
        np.testing.assert_array_equal(reading.weight(state), [True, True, False, True])

    @pytest.mark.slow
    def test_a_problem_stacks_several_sets(self):
        model, state = _swm_with_land()
        every_step = Observations(
            values=jnp.zeros((4, 2)), std=0.5, operator=lambda s: s.h[3, 2:4]
        )
        problem = Problem(
            model=model,
            state=state,
            window=self.WINDOW,
            observations=(every_step, self._track("ssh"), self._track("u")),
            unknowns={"state.h": Gaussian(state.h, 0.01)},
        )
        misfit = problem.misfit(jnp.zeros(problem.size))
        assert misfit.shape == (8 + 4 + 4,)
        # 8 every step, three wet rows of ssh; the u face at x = 7.5 is land too
        assert problem.count == 8 + 3 + 3
        np.testing.assert_array_equal(misfit[8 + 2], 0.0)
        gradient = jax.grad(problem.cost)(jnp.zeros(problem.size))
        assert bool(jnp.all(jnp.isfinite(gradient)))

    @pytest.mark.slow
    def test_a_row_with_no_weight_and_no_std_has_a_finite_gradient(self):
        """std = 0 on a padded or masked row, which carries no weight."""
        model, state = _swm_with_land()
        masked = Observations(
            values=jnp.zeros((4, 2)),
            std=jnp.array([0.5, 0.0]),
            operator=lambda s: s.h[3, 2:4],
            mask=jnp.ones((4, 2), bool).at[:, 1].set(False),
        )
        # the row on land and a padded row, both with std = 0
        padded = dataclasses.replace(
            self._track("ssh"),
            std=jnp.array([1.0, 1.0, 0.0, 0.0]),
            valid=jnp.array([True, True, True, False]),
        )
        problem = Problem(
            model=model,
            state=state,
            window=self.WINDOW,
            observations=(masked, padded),
            unknowns={"state.h": Gaussian(state.h, 0.01)},
        )
        white = jnp.zeros(problem.size)
        assert bool(jnp.all(jnp.isfinite(problem.misfit(white))))
        gradient = jax.grad(problem.cost)(white)
        assert bool(jnp.all(jnp.isfinite(gradient)))


def test_tracks_are_grouped_in_blocks_inside_the_window_and_the_box() -> None:
    """Points at 1, 5, 23 and 26 h, one outside the box and one that is missing."""
    hours = np.array([1, 5, 23, 26, 12, 12])
    track = {
        "time": np.datetime64("2012-10-01") + hours.astype("timedelta64[h]"),
        "lon": np.array([300.0, 300.0, 301.0, 301.0, 320.0, 302.0]),
        "lat": np.full(6, 38.0),
        "ssh": np.array([0.1, 0.2, 0.3, 0.4, 0.5, np.nan]),
    }

    def seen(block: float | None):
        return track_observations(
            [track],
            value="ssh",
            std=0.01,
            start="2012-10-01",
            length=86400.0,
            place=lambda lon, lat: (lat, lon - 300.0),
            box=((33.0, 43.0), (-5.0, 5.0)),
            block=block,
        )

    grouped = seen(21600.0)
    np.testing.assert_allclose(grouped.times, [21600.0, 86400.0])
    np.testing.assert_allclose(grouped.values, [0.2, 0.3], rtol=1e-6)
    np.testing.assert_allclose(grouped.coords, [[38.0, 0.0], [38.0, 1.0]])
    assert grouped.in_time == "nearest"
    np.testing.assert_allclose(seen(None).times, 3600.0 * hours[:3])
    track["lat"] = np.zeros(6)
    with pytest.raises(ValueError, match="no point"):
        seen(None)
