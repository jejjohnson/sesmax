"""Learned terms (sesmax#144): a drag with a field of rates, a network's tendency."""

from __future__ import annotations

import equinox as eqx
import gridax
import jax
import jax.numpy as jnp
import numpy as np
import paramax
import pytest
from param_calls import Flow

from sesmax_param.parameterizations import LinearDrag, NeuralTendency, Parameterization
from sesmax_param.priors import Gaussian, priors, with_prior
from sesmax_testing import LinearSW2DState, LinearSWM2DTermModel


def _descend(loss, params, rate, n_steps):
    """``n_steps`` of gradient descent on the array leaves of ``params``."""

    @eqx.filter_jit
    def run(params):
        def step(params, _):
            grads = eqx.filter_grad(loss)(params)
            return jax.tree.map(lambda p, g: p - rate * g, params, grads), None

        return jax.lax.scan(step, params, None, length=n_steps)[0]

    return run(params)


def _velocity(shape, seed):
    k1, k2 = jax.random.split(jax.random.key(seed))
    return jax.random.normal(k1, shape), jax.random.normal(k2, shape)


class TestLearnableDrag:
    """A ``LinearDrag`` whose rate is a field at T is the learnable drag."""

    def test_a_field_of_rates_on_a_cgrid_is_one_leaf_per_cell(self):
        grid = gridax.CartesianCGrid2D.from_interior(6, 5, 6.0, 5.0)
        r = jnp.full((grid.Ny, grid.Nx), 1e-4)
        drag = LinearDrag(coefficient=r, grid=grid)
        u, v = _velocity((grid.Ny, grid.Nx), seed=0)
        g = eqx.filter_grad(lambda d: jnp.sum(d(0.0, Flow(u=u, v=v)).u))(drag)
        assert g.coefficient.shape == (grid.Ny, grid.Nx)
        # Interior cells next to an interior U face carry a gradient.
        assert bool(jnp.any(g.coefficient[1:-1, 1:-1] != 0.0))

    def test_a_prior_on_a_field_of_rates(self):
        grid = gridax.CartesianCGrid2D.from_interior(4, 4, 4.0, 4.0)
        r = jnp.full((grid.Ny, grid.Nx), 1e-4)
        drag = LinearDrag(coefficient=with_prior(r, Gaussian(1e-4, 5e-5)), grid=grid)
        assert list(priors(drag)) == ["coefficient"]
        np.testing.assert_array_equal(paramax.unwrap(drag).coefficient, r)

    @pytest.mark.slow
    def test_fit_a_field_of_rates_from_synthetic_tendencies(self):
        # Twin: the tendencies of a drag with a rate that varies in x, seen
        # for several flows, fitted from a uniform first guess.
        grid = gridax.CartesianCGrid2D.from_interior(8, 8, 8.0, 8.0)
        x = jnp.linspace(0.0, 1.0, grid.Nx)
        truth = LinearDrag(
            coefficient=0.5 + jnp.broadcast_to(x, (grid.Ny, grid.Nx)), grid=grid
        )
        flows = [Flow(*_velocity((grid.Ny, grid.Nx), seed)) for seed in range(4)]
        observed = [truth(0.0, flow) for flow in flows]

        def loss(drag):
            misfit = 0.0
            for flow, obs in zip(flows, observed, strict=True):
                out = drag(0.0, flow)
                misfit += jnp.sum((out.u - obs.u) ** 2 + (out.v - obs.v) ** 2)
            return misfit

        first = LinearDrag(coefficient=jnp.full((grid.Ny, grid.Nx), 1.0), grid=grid)
        fitted = _descend(loss, first, rate=0.05, n_steps=300)
        assert float(loss(fitted)) < 1e-3 * float(loss(first))
        # The interior rates, which every face average reads, are recovered.
        np.testing.assert_allclose(
            fitted.coefficient[2:-2, 2:-2], truth.coefficient[2:-2, 2:-2], atol=0.05
        )


def _mlp(n_in, n_out, seed=0):
    return eqx.nn.MLP(n_in, n_out, width_size=8, depth=1, key=jax.random.key(seed))


class TestNeuralTendency:
    def test_is_a_parameterization(self):
        term = NeuralTendency(_mlp(2, 2), inputs=("u", "v"), outputs=("u", "v"))
        assert isinstance(term, Parameterization)

    def test_pointwise_is_the_network_at_each_point(self):
        net = _mlp(2, 1)
        term = NeuralTendency(net, inputs=("u", "v"), outputs="v", pointwise=True)
        u, v = _velocity((3, 4), seed=1)
        out = term(0.0, Flow(u=u, v=v))
        by_hand = jax.vmap(jax.vmap(lambda a, b: net(jnp.stack([a, b]))[0]))(u, v)
        np.testing.assert_allclose(out.v, by_hand, rtol=1e-6)
        np.testing.assert_array_equal(out.u, 0.0)

    def test_a_convolution_sees_the_whole_field(self):
        conv = eqx.nn.Conv2d(2, 2, kernel_size=3, padding=1, key=jax.random.key(2))
        term = NeuralTendency(conv, inputs=("u", "v"), outputs=("u", "v"))
        u, v = _velocity((5, 6), seed=3)
        out = term(0.0, Flow(u=u, v=v))
        expected = conv(jnp.stack([u, v]))
        np.testing.assert_allclose(out.u, expected[0], rtol=1e-6)
        np.testing.assert_allclose(out.v, expected[1], rtol=1e-6)

    def test_on_a_grid_the_ghost_ring_is_zero(self):
        grid = gridax.CartesianCGrid2D.from_interior(4, 3, 4.0, 3.0)
        term = NeuralTendency(
            lambda x: x + 1.0, inputs=("u", "v"), outputs=("u", "v"), grid=grid
        )
        u, v = _velocity((grid.Ny, grid.Nx), seed=4)
        out = term(0.0, Flow(u=u, v=v))
        np.testing.assert_allclose(out.u[1:-1, 1:-1], u[1:-1, 1:-1] + 1.0)
        ring = out.u.at[1:-1, 1:-1].set(0.0)
        np.testing.assert_array_equal(ring, 0.0)

    def test_in_a_closed_box_no_flow_goes_through_a_wall(self):
        # A network of ones: du is 1 on every interior U face but the east wall
        # (Nx-2), dv on every interior V face but the north wall (Ny-2).
        grid = gridax.CartesianCGrid2D.from_interior(4, 3, 4.0, 3.0)
        term = NeuralTendency(
            jnp.ones_like,
            inputs=("u", "v"),
            outputs=("u", "v"),
            locations=("U", "V"),
            grid=grid,
        )
        out = term(0.0, Flow(*_velocity((grid.Ny, grid.Nx), seed=6)))
        np.testing.assert_array_equal(out.u[1:-1, -2], 0.0)
        np.testing.assert_array_equal(out.v[-2, 1:-1], 0.0)
        np.testing.assert_array_equal(out.u[1:-1, 1:-2], 1.0)
        np.testing.assert_array_equal(out.v[1:-2, 1:-1], 1.0)

    def test_a_mask_zeroes_land_in_and_out(self):
        grid = gridax.CartesianCGrid2D.from_interior(4, 4, 4.0, 4.0)
        wet = np.ones((grid.Ny, grid.Nx), dtype=bool)
        wet[2:4, 2:4] = False
        mask = gridax.Mask2D.from_mask(wet)
        term = NeuralTendency(
            lambda x: x + 1.0,
            inputs=("u", "v"),
            outputs=("u", "v"),
            locations=("U", "V"),
            input_locations=("U", "V"),
            grid=grid,
            mask=mask,
        )
        u, v = _velocity((grid.Ny, grid.Nx), seed=7)
        u = jnp.where(mask.wet(at="U"), u, jnp.nan)
        v = jnp.where(mask.wet(at="V"), v, jnp.nan)
        out = term(0.0, Flow(u=u, v=v))
        np.testing.assert_array_equal(np.asarray(out.u)[~mask.wet(at="U")], 0.0)
        np.testing.assert_array_equal(np.asarray(out.v)[~mask.wet(at="V")], 0.0)
        assert bool(jnp.isfinite(out.u).all() & jnp.isfinite(out.v).all())

    def test_pointwise_refuses_fields_at_different_points(self):
        with pytest.raises(ValueError, match="half a cell apart"):
            NeuralTendency(
                _mlp(2, 2),
                inputs=("u", "v"),
                outputs=("u", "v"),
                pointwise=True,
                input_locations=("U", "V"),
            )
        term = NeuralTendency(
            _mlp(2, 2),
            inputs=("u", "v"),
            outputs=("u", "v"),
            pointwise=True,
            input_locations=("U", "V"),
            locations=("U", "V"),
            mixed_points=True,
        )
        assert term.mixed_points

    def test_a_wrong_number_of_channels_says_what_it_needs(self):
        term = NeuralTendency(
            _mlp(2, 3), inputs=("u", "v"), outputs=("u", "v"), pointwise=True
        )
        with pytest.raises(ValueError, match="one channel per output field"):
            term(0.0, Flow(u=jnp.ones((2, 2)), v=jnp.ones((2, 2))))

    def test_needs_inputs_and_outputs(self):
        with pytest.raises(ValueError, match="at least one input and one output"):
            NeuralTendency(_mlp(2, 2), inputs=(), outputs=("u",))

    def test_learns_a_linear_drag(self):
        # The law -r u, learned point by point by a linear network.
        net = eqx.nn.Linear(2, 2, key=jax.random.key(5))
        term = NeuralTendency(
            net, inputs=("u", "v"), outputs=("u", "v"), pointwise=True
        )
        truth = LinearDrag(coefficient=0.3)
        flows = [Flow(*_velocity((6, 6), seed)) for seed in range(3)]
        observed = [truth(0.0, flow) for flow in flows]

        def loss(term):
            misfit = 0.0
            for flow, obs in zip(flows, observed, strict=True):
                out = term(0.0, flow)
                misfit += jnp.mean((out.u - obs.u) ** 2 + (out.v - obs.v) ** 2)
            return misfit

        fitted = _descend(loss, term, rate=0.1, n_steps=300)
        np.testing.assert_allclose(fitted.network.weight, -0.3 * np.eye(2), atol=1e-3)
        np.testing.assert_allclose(fitted.network.bias, 0.0, atol=1e-3)

    @pytest.mark.slow
    def test_grad_reaches_the_weights_through_a_model_run(self):
        from sesmax_core.train import rollout

        base = LinearSWM2DTermModel.create(nx=8, ny=8, Lx=1e6, Ly=1e6)
        conv = eqx.nn.Conv2d(2, 2, kernel_size=3, padding=1, key=jax.random.key(0))
        closure = NeuralTendency(
            conv,
            inputs=("u", "v"),
            outputs=("u", "v"),
            locations=("U", "V"),
            input_locations=("U", "V"),
            grid=base.grid,
        )
        model = LinearSWM2DTermModel(terms=base.terms + 1e-6 * closure, grid=base.grid)
        shape = (base.grid.Ny, base.grid.Nx)
        bump = jnp.zeros(shape).at[3:6, 3:6].set(0.1)
        state = LinearSW2DState(h=jnp.zeros(shape), u=bump, v=-bump)

        @eqx.filter_jit
        @eqx.filter_grad
        def grad(model):
            end = rollout(model, state, dt=600.0, n_steps=4)
            return jnp.sum(end.u[-1] ** 2)

        g = grad(model)
        leaves = jax.tree.leaves(eqx.filter(g, eqx.is_array))
        weights = jax.tree.leaves(g.terms.terms[-1].term.network)
        assert all(bool(jnp.isfinite(leaf).all()) for leaf in leaves)
        assert any(float(jnp.abs(w).max()) > 0.0 for w in weights)


class TestNeuralTendencyFields:
    """A `gridax.CField` output keeps its point in the tendency."""

    def test_cfield_output_keeps_stagger_and_structure(self):
        from gridax import CField

        class State(eqx.Module):
            u: CField
            h: CField

        u = CField(jnp.ones((4, 5)), ("y", "x"), loc="U")
        h = CField(jnp.ones((4, 5)), ("y", "x"), loc="T")
        state = State(u=u, h=h)
        term = NeuralTendency(
            lambda x: 2.0 * x,
            inputs=("h",),
            outputs=("u",),
            pointwise=True,
            locations=("U",),
            input_locations=("T",),
            mixed_points=True,
        )
        tend = term(0.0, state)
        assert jax.tree.structure(tend) == jax.tree.structure(state)
        assert tend.u.loc == "U"
        np.testing.assert_allclose(tend.u.data, 2.0)
        assert float(jnp.abs(tend.h.data).max()) == 0.0
        summed = jax.tree.map(jnp.add, tend, tend)
        assert summed.u.loc == "U"
