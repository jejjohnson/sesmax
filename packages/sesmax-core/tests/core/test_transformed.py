"""Tests for ``TransformedModel``, a model seen through an encoder and a decoder.

The chain rule is checked numerically on Lorenz-96: through an invertible pair
(a random linear map, a ``StateAffine``, a Fourier transform with every mode
kept) the encoded run, decoded, is the plain run. A Fourier truncation is the
pair that loses information; its residual is compared with the prototype of
issue #291 (0.17 with 17 of 18 wavenumbers, 0.58 with 12, on one-tier
Lorenz-96 at F = 10 on 36 points).
"""

from __future__ import annotations

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
from gauss_flows_maps.reparam import Reparametrised
from jaxtyping import Array, PyTree

from sesmax_core import Model, ScaledModel, StateAffine, TermModel, TransformedModel
from sesmax_core._src.fields import values
from sesmax_core.terms import Term, implicit
from sesmax_testing import Diffusion1D, Diffusion1DState, L96State, Lorenz96


N = 36


@pytest.fixture(autouse=True)
def _x64():
    """Run in float64, so a chain rule that is exact is checked to rounding."""
    with jax.enable_x64(True):
        yield


class LinearPair(eqx.Module):
    """``z = A x`` and ``x = A⁻¹ z``, with ``A`` a leaf that ``jax.grad`` reaches."""

    A: Array

    def encode(self, state: L96State) -> L96State:
        return L96State(x=self.A @ state.x)

    def decode(self, state: L96State) -> L96State:
        return L96State(x=jnp.linalg.solve(self.A, state.x))


class FourierPair(eqx.Module):
    """Real Fourier coordinates of a periodic state, wavenumbers 0 to ``M`` kept.

    The coordinates are those of an orthonormal real basis (cosines and sines),
    so the pair is a Galerkin projection. With ``M = N // 2`` every mode is kept
    and ``z`` has ``N`` entries; with fewer it has ``2M + 1``.
    """

    M: int = eqx.field(static=True)

    @property
    def _n_sines(self) -> int:
        # The sine of the Nyquist wavenumber is zero on the grid.
        return self.M - 1 if self.M == N // 2 else self.M

    @property
    def _weights(self) -> Array:
        w = jnp.full(self.M + 1, jnp.sqrt(2.0)).at[0].set(1.0)
        return w.at[self.M].set(1.0) if self.M == N // 2 else w

    def encode(self, state: L96State) -> Array:
        c = jnp.fft.rfft(state.x, norm="ortho")
        w, s = self._weights, self._n_sines
        return jnp.concatenate(
            [w * c[: self.M + 1].real, w[1 : s + 1] * c[1 : s + 1].imag]
        )

    def decode(self, z: Array) -> L96State:
        w, s = self._weights, self._n_sines
        c = jnp.zeros(N // 2 + 1, complex).at[: self.M + 1].set(z[: self.M + 1] / w)
        c = c.at[1 : s + 1].add(1j * z[self.M + 1 :] / w[1 : s + 1])
        return L96State(x=jnp.fft.irfft(c, n=N, norm="ortho"))


def _transformed(inner: Model, pair: LinearPair | FourierPair) -> TransformedModel:
    return TransformedModel(inner=inner, encode=pair.encode, decode=pair.decode)


def _random_pair(n: int, seed: int = 0) -> LinearPair:
    A = jnp.eye(n) + 0.3 * jax.random.normal(jax.random.key(seed), (n, n))
    return LinearPair(A=A)


@pytest.fixture
def l96_40() -> Lorenz96:
    return Lorenz96.create(F=8.0)


@pytest.fixture
def x40() -> L96State:
    return L96State(x=8.0 + jax.random.normal(jax.random.key(1), (40,)))


@pytest.fixture(scope="module")
def l96_36_states() -> L96State:
    """States of one-tier Lorenz-96 at F = 10 on 36 points, after a spin-up."""
    with jax.enable_x64(True):
        inner = Lorenz96.create(F=10.0)
        x0 = L96State(x=10.0 + jax.random.normal(jax.random.key(0), (N,)))
        saveat = dfx.SaveAt(ts=jnp.linspace(10.0, 50.0, 200))
        sol = inner.integrate(x0, 0.0, 50.0, 0.01, saveat=saveat, max_steps=None)
        return L96State(x=sol.ys.x)


# ---------------------------------------------------------------------------
# The chain rule, through an invertible pair
# ---------------------------------------------------------------------------


class TestInvertibleLinearPair:
    def test_tendency_is_A_f_of_A_inverse_z(self, l96_40, x40):
        pair = _random_pair(40)
        model = _transformed(l96_40, pair)
        z = pair.encode(x40)
        expected = pair.A @ l96_40.vector_field(0.0, x40).x
        got = model.vector_field(0.0, z).x
        assert jnp.allclose(got, expected, rtol=1e-10, atol=1e-10)

    def test_encoded_run_decoded_is_the_plain_run(self, l96_40, x40):
        pair = _random_pair(40)
        model = _transformed(l96_40, pair)
        z1 = model.integrate(pair.encode(x40), 0.0, 1.0, 0.01).ys
        x1 = l96_40.integrate(x40, 0.0, 1.0, 0.01).ys
        decoded = jax.vmap(pair.decode)(z1).x
        # Measured 1.1e-11 after one time unit of the chaotic model.
        assert jnp.max(jnp.abs(decoded - x1.x)) < 1e-9

    def test_truncation_residual_is_zero(self, l96_40, x40):
        model = _transformed(l96_40, _random_pair(40))
        residual = model.truncation_residual(0.0, x40)
        assert jnp.max(jnp.abs(residual.x)) < 1e-10

    def test_diagnostics_are_the_inner_models_on_the_decoded_state(self, l96_40, x40):
        pair = _random_pair(40)
        model = _transformed(l96_40, pair)
        got = model.diagnose(pair.encode(x40))
        expected = l96_40.diagnose(x40)
        assert jnp.allclose(got.energy, expected.energy, rtol=1e-12)
        assert jnp.allclose(got.mean, expected.mean, atol=1e-12)

    def test_jit_compiles_and_agrees(self, l96_40, x40):
        pair = _random_pair(40)
        model = _transformed(l96_40, pair)
        z = pair.encode(x40)
        step = eqx.filter_jit(lambda m, z: m.step(z, 0.05))
        assert jnp.allclose(step(model, z).x, model.step(z, 0.05).x, atol=1e-12)

    def test_grad_through_the_pair_matches_the_plain_model(self, l96_40, x40):
        """d/dF of a loss on the decoded run equals that of the plain run."""
        pair = _random_pair(40)

        def loss_transformed(inner):
            model = _transformed(inner, pair)
            return jnp.sum(pair.decode(model.step(pair.encode(x40), 0.2)).x ** 2)

        def loss_plain(inner):
            return jnp.sum(inner.step(x40, 0.2).x ** 2)

        got = eqx.filter_jit(eqx.filter_grad(loss_transformed))(l96_40).params.F
        expected = eqx.filter_grad(loss_plain)(l96_40).params.F
        assert jnp.isfinite(got)
        assert jnp.allclose(got, expected, rtol=1e-8)

    def test_grad_reaches_the_leaves_of_the_pair(self, l96_40, x40):
        """The decoded run does not depend on ``A``, so its gradient there is zero.

        It reaches ``A`` through both maps and the solve, and cancels.
        """

        def loss(pair):
            model = _transformed(l96_40, pair)
            return jnp.sum(pair.decode(model.step(pair.encode(x40), 0.2)).x ** 2)

        grad = eqx.filter_jit(eqx.filter_grad(loss))(_random_pair(40)).A
        scale = jnp.sum(l96_40.step(x40, 0.2).x ** 2)
        assert grad.shape == (40, 40)
        assert jnp.max(jnp.abs(grad)) < 1e-8 * scale


class TestAffineCase:
    """A ``StateAffine`` as the pair is ``ScaledModel`` with a time scale of 1."""

    @pytest.fixture
    def affine(self) -> StateAffine:
        return StateAffine(
            loc=L96State(x=jnp.asarray(2.0)), scale=L96State(x=jnp.asarray(4.0))
        )

    def test_tendency_equals_scaled_models(self, l96_40, x40, affine):
        transformed = TransformedModel(
            inner=l96_40, encode=affine.forward, decode=affine.inverse
        )
        scaled = ScaledModel(inner=l96_40, transform=affine)
        y = affine.forward(x40)
        got = transformed.vector_field(0.0, y).x
        expected = scaled.vector_field(0.0, y).x
        # Measured 0.0, as in the prototype.
        assert jnp.max(jnp.abs(got - expected)) < 1e-14

    def test_run_equals_scaled_models(self, l96_40, x40, affine):
        transformed = TransformedModel(
            inner=l96_40, encode=affine.forward, decode=affine.inverse
        )
        scaled = ScaledModel(inner=l96_40, transform=affine)
        y = affine.forward(x40)
        got = transformed.step(y, 0.5).x
        expected = scaled.step(y, 0.5).x
        assert jnp.allclose(got, expected, rtol=1e-12, atol=1e-12)


class TestFourierEveryModeKept:
    def test_round_trip(self, l96_36_states):
        pair = FourierPair(M=N // 2)
        z = pair.encode(L96State(x=l96_36_states.x[0]))
        assert z.shape == (N,)
        # The prototype's round trip was 1e-14.
        assert jnp.max(jnp.abs(pair.encode(pair.decode(z)) - z)) < 1e-13

    def test_run_equals_the_inner_models(self, l96_36_states):
        inner = Lorenz96.create(F=10.0)
        pair = FourierPair(M=N // 2)
        model = _transformed(inner, pair)
        x0 = L96State(x=l96_36_states.x[0])
        z1 = model.integrate(pair.encode(x0), 0.0, 1.0, 0.01).ys[-1]
        x1 = inner.integrate(x0, 0.0, 1.0, 0.01).ys.x[-1]
        # The prototype's was 4.9e-14, measured here 6.5e-14.
        assert jnp.max(jnp.abs(pair.decode(z1).x - x1)) < 1e-12


# ---------------------------------------------------------------------------
# A pair that loses information
# ---------------------------------------------------------------------------


def _residual_ratio(model: TransformedModel, pair: FourierPair, states: L96State):
    """RMS of the residual over RMS of the encoded tendency, on full states."""
    inner = model.inner

    def encoded_tendency(x):
        state = L96State(x=x)
        return jax.jvp(pair.encode, (state,), (inner.vector_field(0.0, state),))[1]

    residual = jax.vmap(lambda x: model.truncation_residual(0.0, L96State(x=x)))(
        states.x
    )
    tendency = jax.vmap(encoded_tendency)(states.x)
    return jnp.sqrt(jnp.mean(residual**2) / jnp.mean(tendency**2))


class TestFourierTruncation:
    @pytest.mark.parametrize(
        ("M", "prototype"),
        [(17, 0.17), (12, 0.58)],
    )
    def test_residual_matches_the_prototype(self, l96_36_states, M, prototype):
        pair = FourierPair(M=M)
        model = _transformed(Lorenz96.create(F=10.0), pair)
        ratio = _residual_ratio(model, pair, l96_36_states)
        # The ratio is a mean over 200 states of one run, and the prototype's
        # over states of another; measured here 0.167 and 0.556.
        assert abs(ratio - prototype) < 0.05

    def test_every_mode_kept_has_no_residual(self, l96_36_states):
        pair = FourierPair(M=N // 2)
        model = _transformed(Lorenz96.create(F=10.0), pair)
        assert _residual_ratio(model, pair, l96_36_states) < 1e-12

    def test_short_run_stays_finite(self, l96_36_states):
        pair = FourierPair(M=12)
        model = _transformed(Lorenz96.create(F=10.0), pair)
        z0 = pair.encode(L96State(x=l96_36_states.x[0]))
        assert z0.shape == (2 * 12 + 1,)
        z1 = model.integrate(z0, 0.0, 20.0, 0.01, max_steps=None).ys
        assert bool(jnp.all(jnp.isfinite(z1)))

    @pytest.mark.slow
    def test_long_run_stays_finite(self, l96_36_states):
        """12 of 18 wavenumbers for 2,000 time units, as in the prototype's table."""
        pair = FourierPair(M=12)
        model = _transformed(Lorenz96.create(F=10.0), pair)
        z0 = pair.encode(L96State(x=l96_36_states.x[0]))
        saveat = dfx.SaveAt(ts=jnp.linspace(100.0, 2000.0, 2000))
        zs = model.integrate(z0, 0.0, 2000.0, 0.01, saveat=saveat, max_steps=None).ys
        assert bool(jnp.all(jnp.isfinite(zs)))
        # The prototype's mean was 1.353 and the full model's 2.573; measured
        # here 1.360.
        mean = jnp.mean(jax.vmap(pair.decode)(zs).x)
        assert abs(mean - 1.353) < 0.1


# ---------------------------------------------------------------------------
# Boundaries and terms
# ---------------------------------------------------------------------------


class Pinned(Model):
    """Decay with the first entry pinned to zero by its boundary condition."""

    def vector_field(
        self, t: float, state: PyTree, args: PyTree | None = None
    ) -> PyTree:
        return L96State(x=-state.x)

    def apply_boundary_conditions(self, state: PyTree) -> PyTree:
        return L96State(x=state.x.at[0].set(0.0))


class Decay(Term):
    rate: float

    def __call__(self, t, state, args=None):
        return jax.tree_util.tree_map(lambda x: -self.rate * x, state)


def test_boundaries_are_the_inner_models_conjugated(x40):
    pair = _random_pair(40)
    model = _transformed(Pinned(), pair)
    z = pair.encode(x40)
    got = model.apply_boundary_conditions(z).x
    expected = pair.encode(Pinned().apply_boundary_conditions(pair.decode(z))).x
    assert jnp.allclose(got, expected, atol=1e-12)
    # Saved states carry them: the decoded first entry is zero.
    zs = model.integrate(z, 0.0, 0.1, 0.01).ys
    assert jnp.max(jnp.abs(jax.vmap(pair.decode)(zs).x[:, 0])) < 1e-12


def test_imex_split_survives(x40):
    inner = TermModel(terms=Decay(rate=1.0) + implicit(Decay(rate=2.0)))
    model = _transformed(inner, _random_pair(40))
    terms = model.build_terms()
    assert isinstance(terms, dfx.MultiTerm)
    assert len(terms.terms) == 2


class TestGhostCells:
    """A decoder that leaves the ghost ring empty, on a model that fills it.

    The encoder keeps every interior value, so the pair is invertible on what
    the model evolves. Every path of the wrapped model must fill the ghosts of
    the decoded state as the inner model does, or the boundary cells see zero.
    Before the fix the residual was 0.23 and ``as_forward_model`` differed
    from ``step`` by 2.3e-3.
    """

    NX = 16

    @staticmethod
    def encode(state: Diffusion1DState) -> Array:
        return values(state.u)[1:-1]

    @classmethod
    def decode(cls, z: Array) -> Diffusion1DState:
        return Diffusion1DState(u=jnp.zeros(cls.NX + 2).at[1:-1].set(z))

    @pytest.fixture
    def setup(self) -> tuple[Diffusion1D, TransformedModel, Diffusion1DState]:
        inner = Diffusion1D.create(nx=self.NX)
        u = jnp.sin(jnp.linspace(0.0, 2.0 * jnp.pi, self.NX + 2))
        x = inner.apply_boundary_conditions(Diffusion1DState(u=u))
        model = TransformedModel(inner=inner, encode=self.encode, decode=self.decode)
        return inner, model, x

    def test_tendency_is_the_inner_tendency_on_the_interior(self, setup):
        inner, model, x = setup
        expected = self.encode(inner.vector_field(0.0, x))
        got = model.vector_field(0.0, self.encode(x))
        assert jnp.allclose(got, expected, atol=1e-12)

    def test_truncation_residual_is_zero(self, setup):
        _, model, x = setup
        assert jnp.max(jnp.abs(model.truncation_residual(0.0, x))) < 1e-12

    @pytest.mark.slow
    def test_forward_model_agrees_with_step(self, setup):
        inner, model, x = setup
        z = self.encode(x)
        stepped = model.step(z, 0.01)
        forward = model.as_forward_model(dt=0.01, dt0=0.01).step(z, 0.01)
        assert jnp.allclose(stepped, self.encode(inner.step(x, 0.01)), atol=1e-12)
        assert jnp.allclose(forward, stepped, atol=1e-12)


# ---------------------------------------------------------------------------
# A pair that is not a round trip, and a pair with a constrained parameter
# ---------------------------------------------------------------------------


class Still(Model):
    """No dynamics and boundary conditions that change nothing."""

    def vector_field(
        self, t: float, state: PyTree, args: PyTree | None = None
    ) -> PyTree:
        return L96State(x=jnp.zeros_like(state.x))

    def apply_boundary_conditions(self, state: PyTree) -> PyTree:
        return state


@pytest.mark.slow
def test_state_is_kept_when_encode_decode_is_not_a_round_trip():
    """``encode(decode(z)) = z / 2``: with no dynamics the state must not move.

    Before the fix the boundaries were applied as ``encode(bc(decode(z)))``,
    so one step took ``z = 1`` to 0.25 and every saved state decayed.
    """
    model = TransformedModel(
        inner=Still(), encode=lambda s: s.x, decode=lambda z: L96State(x=z / 2)
    )
    z = jnp.ones(4)
    assert jnp.array_equal(model.apply_boundary_conditions(z), z)
    assert jnp.array_equal(model.step(z, 0.1), z)
    saveat = dfx.SaveAt(ts=jnp.array([0.1, 0.2, 0.3]))
    zs = model.integrate(z, 0.0, 0.3, 0.1, saveat=saveat).ys
    assert jnp.array_equal(zs, jnp.ones((3, 4)))


class ConstrainedScale(eqx.Module):
    """``z = s x`` with ``s`` a constrained parameter, positive by softplus."""

    s: PyTree

    def encode(self, state: L96State) -> Array:
        return self.s * state.x

    def decode(self, z: Array) -> L96State:
        return L96State(x=z / self.s)


def test_constrained_parameter_in_the_pair_steps_and_integrates(x40):
    """The pair's wrapped parameter is unwrapped on every path, not only one.

    Before the fix ``build_terms`` passed the still-wrapped maps to the terms,
    so ``step`` and ``integrate`` raised ``TypeError``.
    """
    inner = Lorenz96.create(F=8.0)
    codec = ConstrainedScale(s=Reparametrised("softplus").parameter(2.0))
    model = TransformedModel(inner=inner, encode=codec.encode, decode=codec.decode)
    z = 2.0 * x40.x
    expected = 2.0 * inner.step(x40, 0.05).x
    assert jnp.allclose(model.step(z, 0.05), expected, atol=1e-10)
    zs = model.integrate(z, 0.0, 0.05, 0.05).ys
    assert jnp.allclose(zs[-1], expected, atol=1e-10)
