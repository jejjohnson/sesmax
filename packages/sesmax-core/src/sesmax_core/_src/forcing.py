"""Forcing protocol for sesmax models, and the slot that lifts a forcing into a term.

A forcing is a field of time and place (:class:`ForcingProtocol`).
:class:`ForcingTerm` lifts it onto a state component as a tendency, the
contract the term algebra (:mod:`sesmax_core._src.terms`) evaluates, and
:func:`add_to` and :func:`add_vector_to` say where it is written. The
reduced-order bases and the forcing terms built on this slot are in
``sesmax_param``.
"""

from __future__ import annotations

import abc
from collections.abc import Callable

import diffrax as dfx
import equinox as eqx
import jax.numpy as jnp
import jax.tree_util as jtu
from functax.interp import LocalScheme, Policies, SeriesScheme
from integrix.march import SampledPath
from jaxtyping import Array, PyTree

from sesmax_core._src.fields import each
from sesmax_core._src.terms import Term


class ForcingProtocol(eqx.Module):
    """Base class for forcing terms.

    Forcing objects are callable modules that return a forcing field
    given a time and grid. They compose with sesmax models via the
    ``forcing`` attribute.
    """

    @abc.abstractmethod
    def __call__(self, t: float, grid: eqx.Module) -> Array:
        """Evaluate forcing at time ``t`` on ``grid``."""
        ...


class ConstantForcing(ForcingProtocol):
    """Time-independent forcing field."""

    field: Array

    def __call__(self, t: float, grid: eqx.Module) -> Array:
        return self.field


class NoForcing(ForcingProtocol):
    """Zero forcing (free evolution)."""

    def __call__(self, t: float, grid: eqx.Module) -> Array:
        return jnp.float32(0.0)


class InterpolatedForcing(ForcingProtocol):
    """Forcing from samples (t_k, u_k), read between them as a diffrax path.

    The path is a ``diffrax.LinearInterpolation``, a
    ``diffrax.CubicInterpolation``, or an integrix ``SampledPath`` over any
    functax 1-D scheme, such as a C² spline or a PCHIP that stays between
    neighbouring samples.

    The reconstruction has a kink at each t_k, and a step that straddles one
    loses order. Pass ``step_ts`` to the step control, or take fixed steps
    that divide the sample spacing.

    Args:
        path: A diffrax path built from data.

    Examples:
        River discharge through PCHIP, which cannot go negative:

        >>> import jax.numpy as jnp
        >>> from functax.interp import Pchip
        >>> from sesmax_core.forcing import InterpolatedForcing
        >>> ts = jnp.array([0.0, 1.0, 2.0, 3.0])
        >>> discharge = jnp.array([0.0, 0.0, 4.0, 0.0])
        >>> river = InterpolatedForcing.from_data(ts, discharge, method=Pchip())
        >>> bool(river(0.5, None) >= 0.0)
        True
        >>> river.step_ts.tolist()
        [0.0, 1.0, 2.0, 3.0]
    """

    path: dfx.AbstractPath

    def __call__(self, t: float, grid: eqx.Module) -> Array:
        """Evaluate interpolated forcing at time ``t``."""
        return self.path.evaluate(t)

    @property
    def step_ts(self) -> Array:
        """The sample times t_k; pass them to a step controller's ``step_ts``.

        Every path that `from_data` builds carries them; a path of another
        type needs a ``ts`` of its own.
        """
        return self.path.ts

    @staticmethod
    def from_data(
        ts: Array,
        values: Array,
        method: str | LocalScheme | SeriesScheme = "linear",
        *,
        outside: str = "extrapolate",
    ) -> InterpolatedForcing:
        """Build an ``InterpolatedForcing`` from tabulated data.

        Args:
            ts: Time coordinates with shape ``(T,)``.
            values: Forcing values with shape ``(T, ...)``.
            method: ``"linear"`` (default) or ``"cubic"`` for diffrax's paths,
                whose cubic takes its slopes from the backward secants, or a
                functax 1-D scheme (``functax.interp.Linear()``,
                ``CubicSpline()``, ``Pchip()``, ...).
            outside: What a scheme does past the samples: ``"extrapolate"``
                (default, as diffrax's paths do), ``"clamp"`` to hold the end
                values, or ``"nan"``. A cubic scheme's end piece can leave the
                data's range. Diffrax's two methods always extrapolate.

        Returns:
            An ``InterpolatedForcing`` instance.

        Raises:
            ValueError: If ``method`` is an unknown string, if ``outside`` is
                set for a diffrax method, or if ``method`` is neither a string
                nor a functax scheme.
        """
        if not isinstance(method, str):
            policies = Policies(outside=outside)
            path = SampledPath.fit(method, ts, values, policies=policies)
            return InterpolatedForcing(path=path)
        if outside != "extrapolate":
            msg = f"method={method!r} always extrapolates, got outside={outside!r}"
            raise ValueError(msg)
        if method == "linear":
            path = dfx.LinearInterpolation(ts=ts, ys=values)
        elif method == "cubic":
            coeffs = dfx.backward_hermite_coefficients(ts=ts, ys=values)
            path = dfx.CubicInterpolation(ts=ts, coeffs=coeffs)
        else:
            msg = f"Unknown method {method!r}, expected 'linear' or 'cubic'"
            raise ValueError(msg)
        return InterpolatedForcing(path=path)


def _added(leaf: Array, field: Array, layer: int | None) -> Array:
    """``leaf + field``, or ``field`` added to one layer of ``leaf``."""
    return leaf.at[layer].add(field) if layer is not None else leaf + field


def add_to(
    component: str,
    layer: int | None = None,
) -> Callable[[PyTree, Array], PyTree]:
    """Build a placement that adds a field onto one named state component.

    Mirrors the QG/SWM convention of writing forcing onto a single tendency
    component (and optionally a single layer), e.g. ``dq[0] += field``.
    A component held as a `gridax.CField` stays on its point.

    Args:
        component: Name of the state attribute to add the field to (e.g. ``"q"``).
        layer: Optional layer index for a stacked component; ``None`` adds to
            the whole component.

    Returns:
        A ``place(zeros, field) -> tendency`` callable for :class:`ForcingTerm`.
    """

    def _place(zeros: PyTree, field: Array) -> PyTree:
        leaf = each(lambda a: _added(a, field, layer), getattr(zeros, component))
        return eqx.tree_at(lambda s: getattr(s, component), zeros, leaf)

    return _place


class ForcingTerm(Term):
    """Lift a :class:`ForcingProtocol` field into the term algebra as a tendency.

    Resolves the contract mismatch between a forcing
    (``(t, grid) -> field``) and a model right-hand-side term
    (``(t, state, args) -> tendency``). ``place`` writes the field onto the
    target state component, returning a tendency pytree that is zero everywhere
    else — the generalisation of QG's ``dq = dq.at[0].add(tau0 * wind_forcing)``.

    Attributes:
        forcing: The forcing whose field is lifted.
        place: A ``(zeros_tendency, field) -> tendency`` placement, typically
            from :func:`add_to`.
        grid: Optional grid passed to the forcing as its ``grid`` argument, so
            grid-dependent forcings (those evaluating from ``grid.coords``) work
            inside the term algebra — the term carries the grid the RHS does not
            supply. ``None`` (the default) suits forcings that ignore ``grid``
            (``BasisForcing``, ``ConstantForcing``, ``SeasonalWindForcing``).
    """

    forcing: ForcingProtocol
    place: Callable[[PyTree, Array], PyTree] = eqx.field(static=True)
    grid: eqx.Module | None = None

    def __call__(self, t: float, state: PyTree, args: PyTree | None = None) -> PyTree:
        field = self.forcing(t, self.grid)
        zeros = jtu.tree_map(lambda leaf: leaf * 0.0, state)
        return self.place(zeros, field)


def add_vector_to(
    components: tuple[str, ...],
    layer: int | None = None,
) -> Callable[[PyTree, Array], PyTree]:
    """Build a placement that adds a component-major field onto named components.

    The vector counterpart of :func:`add_to`: ``field[i]`` is written onto
    ``components[i]`` (e.g. the ``(u, v)`` velocity components), optionally at a
    single layer. Used as the ``place`` of a :class:`ForcingTerm` wrapping a
    ``sesmax_param.VectorBasisForcing``.

    Args:
        components: State attribute names, one per field component, in order.
        layer: Optional layer index for stacked components.

    Returns:
        A ``place(zeros, field) -> tendency`` callable, with ``field`` shaped
        ``(len(components), *grid)``.
    """

    def _place(zeros: PyTree, field: Array) -> PyTree:
        out = zeros
        for i, comp in enumerate(components):
            leaf = each(lambda a, i=i: _added(a, field[i], layer), getattr(out, comp))
            out = eqx.tree_at(lambda s, c=comp: getattr(s, c), out, leaf)
        return out

    return _place
