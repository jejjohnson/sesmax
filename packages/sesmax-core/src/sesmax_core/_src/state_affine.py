"""Per-leaf affine maps on model states: non-dimensionalisation and standardisation.

Moved from somax 9cb19b3: the ``StateAffine`` half of
``somax/_src/core/transforms.py`` (from ``SCALE_KIND_RULES`` on). The
stratification profile and modal transform of that module live in
``sesmax_core._src.gfd``.
"""

from __future__ import annotations

import dataclasses
import math
import warnings
from collections.abc import Callable, Mapping
from typing import Any

import equinox as eqx
import jax
import jax.core
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np
from jaxtyping import Array, PyTree

from sesmax_core._src.fields import is_field, map_fields, values
from sesmax_core._src.scales import Scales


#: ``(loc, scale)`` rule per *semantic kind* of field. A kind says what
#: a field means physically — which is what fixes its scaling — rather
#: than what it happens to be called.
SCALE_KIND_RULES: dict[str, Callable[[Scales], tuple[float, float]]] = {
    "velocity": lambda s: (0.0, s.U),
    "thickness": lambda s: (s.H, s.eta),
    "height_anomaly": lambda s: (0.0, s.eta),
    "vorticity": lambda s: (0.0, s.vorticity),
    "streamfunction": lambda s: (0.0, s.streamfunction),
    # an energy per unit mass
    "energy": lambda s: (0.0, s.U**2),
    # A transported scalar has no scale in ``Scales`` — its amplitude
    # is set by the initial condition, not by the flow — so it is left
    # alone. Declared rather than left unknown so it does not warn.
    "tracer": lambda s: (0.0, 1.0),
}

#: Fallback kind per field *name*, for a state that declares nothing.
#: A name is only a hint: ``h`` is a total thickness in the nonlinear
#: shallow-water models but a height anomaly in the linear ones, and
#: ``u`` is a C-grid velocity in the ocean models but a T-point scalar
#: in the pde family. A state whose fields depart from these defaults
#: says so with :attr:`~sesmax_core._src.types.State.scale_kinds`, which
#: is consulted first.
DEFAULT_FIELD_KINDS: dict[str, str] = {
    "u": "velocity",
    "v": "velocity",
    "w": "velocity",
    "h": "thickness",
    "eta": "height_anomaly",
    "q": "vorticity",
    "zeta": "vorticity",
    "omega": "vorticity",
    "psi": "streamfunction",
}


def _field_kind(state_cls: type, name: str) -> str | None:
    """Semantic kind of ``state_cls.name``, or ``None`` if unknown."""
    declared = getattr(state_cls, "scale_kinds", {})
    if name in declared:
        return declared[name]
    return DEFAULT_FIELD_KINDS.get(name)


class StateAffine(eqx.Module):
    """Per-leaf affine map on a ``State`` pytree: ``y = (x - loc) / scale``.

    One abstraction serves both jobs that need a change of state
    variables:

    * **Non-dimensionalisation** — ``loc`` and ``scale`` come from a
      :class:`~sesmax_core._src.scales.Scales` via :meth:`from_scales`,
      giving ``u' = u/U``, ``h' = (h - H)/dH``, ``q' = q/(U/L)``.
    * **Standardisation** — ``loc`` and ``scale`` are the sample mean
      and standard deviation from :meth:`from_samples`, per field or
      per gridpoint.

    They are the same map, so they compose (:meth:`compose`), invert,
    and can be used interchangeably by the DA flattening bridge, by
    ML input/output pipelines, and by ``ScaledModel``.

    Attributes:
        loc: Pytree matching the state's structure, with a plain array or
            number per field; each is broadcastable against the field.
        scale: Pytree of the same structure. Leaves must be non-zero.

    Notes:
        ``loc`` and ``scale`` are ordinary pytrees, so a leaf may be a
        scalar (one number for the whole field), a per-layer column of
        shape ``(nl, 1, 1)``, or a full per-gridpoint array.
    """

    loc: PyTree
    scale: PyTree

    # ------------------------------------------------------------------
    # Core maps
    # ------------------------------------------------------------------

    def forward(self, state: PyTree) -> PyTree:
        """Map a state into transformed coordinates: ``(x - loc) / scale``."""
        return map_fields(
            lambda x, loc, scale: (x - loc) / scale, state, self.loc, self.scale
        )

    def inverse(self, state: PyTree) -> PyTree:
        """Map a transformed state back: ``x * scale + loc``."""
        return map_fields(
            lambda y, loc, scale: y * scale + loc, state, self.loc, self.scale
        )

    def log_det(self, state: PyTree) -> Array:
        """Log-determinant of the forward map's Jacobian at ``state``.

        The Jacobian of a fixed affine map is the constant diagonal
        ``1 / scale``, so this does not depend on the values in
        ``state`` — only on its shapes, which say how many elements a
        broadcast scalar ``scale`` covers.

        Args:
            state: A state, used for its leaf shapes only.

        Returns:
            Scalar ``-sum(n_elements * log(scale))`` over all leaves.
        """
        terms = jtu.tree_map(
            lambda x, scale: jnp.sum(
                jnp.broadcast_to(jnp.log(jnp.abs(scale)), jnp.shape(values(x)))
            ),
            state,
            self.scale,
            is_leaf=is_field,
        )
        leaves = jtu.tree_leaves(terms)
        total = sum(leaves) if leaves else jnp.asarray(0.0)
        return -jnp.asarray(total)

    # flowjax-compatible signatures. Keeping these means a learned prior
    # can chain a flow onto a fixed physical scaling without an adapter
    # layer in between (see the optional ``sesmax-core[flows]`` extra).
    def transform_and_log_det(
        self, state: PyTree, condition: PyTree | None = None
    ) -> tuple[PyTree, Array]:
        """``(forward(state), log_det(state))``; ``condition`` is ignored."""
        del condition
        return self.forward(state), self.log_det(state)

    def inverse_and_log_det(
        self, state: PyTree, condition: PyTree | None = None
    ) -> tuple[PyTree, Array]:
        """``(inverse(state), -log_det(state))``; ``condition`` is ignored."""
        del condition
        return self.inverse(state), -self.log_det(state)

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------

    @classmethod
    def identity(cls, state: PyTree) -> StateAffine:
        """The no-op transform matching ``state``'s structure."""
        return cls(
            loc=jtu.tree_map(lambda _: 0.0, state, is_leaf=is_field),
            scale=jtu.tree_map(lambda _: 1.0, state, is_leaf=is_field),
        )

    @classmethod
    def from_scales(
        cls,
        state_cls: type,
        scales: Scales,
        *,
        template: Any = None,
        **per_field: float | tuple[float, float] | dict[str, Any],
    ) -> StateAffine:
        """Build the physical non-dimensionalising transform for a state type.

        Each field of ``state_cls`` is resolved to a semantic kind —
        ``state_cls.scale_kinds`` first, then :data:`DEFAULT_FIELD_KINDS`
        — and scaled by the matching entry of :data:`SCALE_KIND_RULES`.
        A field with no kind gets the identity ``(0, 1)`` and a
        warning, since silently leaving a field dimensional is the kind
        of thing that produces a plausible-looking wrong answer.

        Args:
            state_cls: The ``State`` subclass to build the transform
                for. Its dataclass fields define the pytree structure.
            scales: Characteristic scales to derive ``loc``/``scale``
                from.
            template: A ``state_cls`` instance whose static fields
                (``eqx.field(static=True)``, such as a shape) ``loc``
                and ``scale`` copy, so their pytree structure matches the
                states they map. Required when a static field has no
                default; otherwise static fields take their defaults.
            **per_field: Overrides keyed by field name. A bare number
                sets ``scale`` and leaves ``loc`` at zero; a
                ``(loc, scale)`` pair or a ``{"loc": ..., "scale": ...}``
                mapping sets both. Values may be arrays, which is how
                a multilayer model supplies a per-layer ``(nl, 1, 1)``
                thickness scale.

        Returns:
            A ``StateAffine`` whose ``loc``/``scale`` are instances of
            ``state_cls``.

        Raises:
            ValueError: If an override names a field the state does not
                have, if any resolved scale is zero, or if a static field
                has no default and no ``template`` is given.
        """
        fields = _state_field_names(state_cls)
        static = _static_field_values(state_cls, template)

        unknown = set(per_field) - set(fields)
        if unknown:
            raise ValueError(
                f"StateAffine.from_scales: {state_cls.__name__} has no field(s) "
                f"{sorted(unknown)}. Known fields: {sorted(fields)}."
            )

        locs: dict[str, Any] = {}
        scale_values: dict[str, Any] = {}
        undescribed: list[str] = []

        for name in fields:
            if name in per_field:
                loc, scale = _parse_override(name, per_field[name])
            elif (kind := _field_kind(state_cls, name)) in SCALE_KIND_RULES:
                loc, scale = SCALE_KIND_RULES[kind](scales)
            else:
                loc, scale = 0.0, 1.0
                undescribed.append(name)
            locs[name] = loc
            scale_values[name] = scale

        if undescribed:
            warnings.warn(
                f"StateAffine.from_scales: no scale rule for field(s) "
                f"{sorted(undescribed)} of {state_cls.__name__}; they are left "
                "dimensional (loc=0, scale=1). Pass an explicit override, or "
                "declare its kind in the state's scale_kinds.",
                UserWarning,
                stacklevel=2,
            )

        _check_nonzero_scales(scale_values)
        return cls(
            loc=state_cls(**static, **locs),
            scale=state_cls(**static, **scale_values),
        )

    @classmethod
    def from_samples(
        cls,
        states: PyTree,
        *,
        per_gridpoint: bool = False,
        eps: float = 1e-8,
        mask: Any | None = None,
        at: Mapping[str, str] | None = None,
    ) -> StateAffine:
        """Build a standardising transform from stacked samples.

        Args:
            states: A state pytree whose leaves carry a leading sample
                axis (time or ensemble member).
            per_gridpoint: If ``True``, reduce over the sample axis only,
                giving one ``(loc, scale)`` per gridpoint. If ``False``
                (default), reduce over every axis, giving one number per
                field.
            eps: Lower bound on the returned scale, strictly positive.
                A field the dynamics never touch has exactly zero
                sample variance, and dividing by it would produce
                inf/NaN.
            mask: Optional gridax ``Mask2D``/``Mask3D``. Dry cells
                are excluded from the statistics and are given the
                identity ``(0, 1)``, so masked fields round-trip
                unchanged and land sentinels cannot contaminate wet
                cells. A `gridax.CField` is masked on the point it
                sits on, and an array on the one ``at`` gives.

                With ``per_gridpoint=False`` the wet-cell statistics
                are still a single number per field, but they are
                broadcast back over the grid so that dry cells keep
                the identity ``(0, 1)``.

            at: The point of each array field on a mask, by field name:
                ``"T"`` (the default), ``"U"``, ``"V"``, ``"X"`` or
                ``"W"``. Not for a `gridax.CField`, which knows its own.

        Returns:
            A ``StateAffine`` whose ``loc``/``scale`` share the state's
            structure.

        Raises:
            ValueError: If ``eps`` is not finite and strictly positive,
                or ``at`` names a field that is not an array of the state.
        """
        if not math.isfinite(eps) or eps <= 0.0:
            raise ValueError(
                f"StateAffine.from_samples: eps must be a finite positive "
                f"number; got {eps!r}. It is the floor on the returned "
                f"scale, so zero leaves a constant field with a scale of "
                f"zero and a transform that cannot be inverted."
            )
        points = _leaf_points(states, at or {})

        def moments(point: Any, samples: Array) -> _Moments:
            wet = _field_mask(mask, point, samples)
            axis: int | tuple[int, ...]
            axis = 0 if per_gridpoint else tuple(range(jnp.ndim(samples)))
            mean, std = _masked_moments(samples, wet, axis=axis, eps=eps)
            if wet is None or per_gridpoint:
                return _Moments(mean, std)
            # Fieldwise reduction collapses to a scalar, which would
            # hand a dry cell the wet cells' statistics and so move its
            # land sentinel and count it in the log-determinant.
            # Broadcast back over the grid, identity on land.
            dry_safe = wet[0] if jnp.ndim(wet) == jnp.ndim(samples) else wet
            return _Moments(
                jnp.where(dry_safe, mean, 0.0),
                jnp.where(dry_safe, std, 1.0),
            )

        pairs = _tree_map_with(moments, states, points)
        return cls(
            loc=jtu.tree_map(lambda p: p.mean, pairs),
            scale=jtu.tree_map(lambda p: p.std, pairs),
        )

    # ------------------------------------------------------------------
    # Composition
    # ------------------------------------------------------------------

    def compose(self, other: StateAffine) -> StateAffine:
        """Return the transform applying ``other`` first, then ``self``.

        ``self.compose(other).forward(x) == self.forward(other.forward(x))``.
        With ``y = (x - l2)/s2`` and ``z = (y - l1)/s1`` the composition
        is ``z = (x - (l2 + s2 * l1)) / (s1 * s2)``.

        Args:
            other: The transform applied first.

        Returns:
            The composed ``StateAffine``.
        """
        loc = jtu.tree_map(
            lambda l1, s2, l2: l2 + s2 * l1, self.loc, other.scale, other.loc
        )
        scale = jtu.tree_map(lambda s1, s2: s1 * s2, self.scale, other.scale)
        return StateAffine(loc=loc, scale=scale)


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------


def _state_field_names(state_cls: type) -> tuple[str, ...]:
    """Names of the pytree fields of an equinox ``Module`` subclass.

    ``dataclasses.fields`` rather than ``__dataclass_fields__``: the
    latter also lists ``ClassVar`` pseudo-fields, which is how a state
    declares its ``scale_kinds``, and those are metadata about the state
    rather than part of it. Static fields
    (``eqx.field(static=True)``, such as a shape) are skipped too: they
    are not pytree leaves, and the affine map leaves them at their
    defaults.
    """
    if not getattr(state_cls, "__dataclass_fields__", None):
        raise TypeError(
            f"StateAffine.from_scales: {state_cls!r} is not an equinox Module "
            "with dataclass fields."
        )
    return tuple(
        field.name
        for field in dataclasses.fields(state_cls)
        if not field.metadata.get("static", False)
    )


def _static_field_values(state_cls: type, template: Any) -> dict[str, Any]:
    """The static fields to build ``state_cls`` with, taken from ``template``.

    Without a template, static fields take their defaults; a static field
    with no default then cannot be filled in, so it is an error.
    """
    static = [
        field
        for field in dataclasses.fields(state_cls)
        if field.metadata.get("static", False)
    ]
    if template is not None:
        if not isinstance(template, state_cls):
            raise TypeError(
                f"StateAffine.from_scales: template must be a "
                f"{state_cls.__name__}, got {type(template).__name__}."
            )
        return {field.name: getattr(template, field.name) for field in static}
    required = [
        field.name
        for field in static
        if field.default is dataclasses.MISSING
        and field.default_factory is dataclasses.MISSING
    ]
    if required:
        raise ValueError(
            f"StateAffine.from_scales: {state_cls.__name__} has static field(s) "
            f"{required} without a default; pass template=<a "
            f"{state_cls.__name__}> to take their values from."
        )
    return {}


def _leaf_field_names(state: PyTree) -> list[str]:
    """Field names of ``state``'s leaves, in tree-flatten order.

    Falls back to empty names for pytrees that are not modules, which
    simply means that ``at`` cannot name those leaves.
    """
    if not getattr(type(state), "__dataclass_fields__", None):
        return [""] * len(jtu.tree_leaves(state))
    names = []
    for name in _state_field_names(type(state)):
        value = getattr(state, name)
        names.extend([name] * len(jtu.tree_leaves(value)))
    return names


def _leaf_points(state: PyTree, at: Mapping[str, str]) -> list[Any]:
    """The point of each leaf of a state: its stagger, or the one ``at`` gives."""
    names = _leaf_field_names(state)
    fields = jtu.tree_leaves(state, is_leaf=is_field)
    if len(fields) != len(names):  # pragma: no cover - a CField is one leaf
        raise ValueError("a CField holds one array")
    arrays = {n for n, x in zip(names, fields, strict=True) if not is_field(x)}
    unknown = sorted(set(at) - arrays)
    if unknown:
        raise ValueError(
            f"StateAffine.from_samples: at names {unknown}, which are not array "
            f"fields of the state; those are {sorted(arrays)}"
        )
    return [
        x.stagger if is_field(x) else at.get(name, "T")
        for name, x in zip(names, fields, strict=True)
    ]


def _tree_map_with(
    fn: Callable[[Any, Array], Any], tree: PyTree, extra: list[Any]
) -> PyTree:
    """``tree_map`` over the arrays of the fields, with the entries of ``extra``.

    The result has a plain leaf per field, located or not.
    """
    leaves, treedef = jtu.tree_flatten(tree, is_leaf=is_field)
    mapped = [fn(x, values(leaf)) for x, leaf in zip(extra, leaves, strict=True)]
    return jtu.tree_unflatten(treedef, mapped)


@dataclasses.dataclass(frozen=True)
class _Moments:
    """A ``(mean, std)`` pair produced by :meth:`StateAffine.from_samples`.

    A plain 2-tuple would be ambiguous: ``from_samples`` accepts any
    pytree, and a state that *is* a two-element tuple — or that holds
    one — would have its own structural node mistaken for a generated
    pair, splitting one child's statistics into ``loc`` and the
    other's into ``scale``. This type is not a registered pytree node,
    so ``tree_map`` treats it as an opaque leaf and only these pairs
    can be unpacked.
    """

    mean: Any
    std: Any


def _parse_override(
    name: str, value: float | tuple[float, float] | dict[str, Any]
) -> tuple[Any, Any]:
    """Normalise a ``from_scales`` override into a ``(loc, scale)`` pair."""
    if isinstance(value, dict):
        extra = set(value) - {"loc", "scale"}
        if extra:
            raise ValueError(
                f"StateAffine.from_scales: override for {name!r} has unexpected "
                f"key(s) {sorted(extra)}; expected 'loc' and/or 'scale'."
            )
        return value.get("loc", 0.0), value.get("scale", 1.0)
    if isinstance(value, tuple):
        if len(value) != 2:
            raise ValueError(
                f"StateAffine.from_scales: tuple override for {name!r} must be "
                f"(loc, scale); got {len(value)} element(s)."
            )
        return value[0], value[1]
    return 0.0, value


def _check_nonzero_scales(scales: dict[str, Any]) -> None:
    """Reject a zero scale, which would make the transform non-invertible.

    Every entry is checked, not just scalars: the per-layer
    ``(nl, 1, 1)`` and per-gridpoint overrides are the whole point of
    allowing arrays here, and one zero among them divides by zero in
    :meth:`StateAffine.forward` and sends the log-determinant to
    infinity just as surely as a scalar zero would.

    Traced values are skipped — there is nothing to test at trace time,
    and raising on a tracer would make the constructor unusable inside
    ``jit``.
    """
    for name, value in scales.items():
        array = jnp.asarray(value)
        if isinstance(array, jax.core.Tracer):  # pragma: no cover - jit only
            continue
        values = np.asarray(array)
        if bool(np.any(values == 0.0)):
            where = "is zero" if array.ndim == 0 else "has a zero entry"
            raise ValueError(
                f"StateAffine.from_scales: scale for {name!r} {where}, so the "
                "transform would not be invertible."
            )
        # Non-finite is as fatal as zero, and the zero test misses it:
        # NaN contaminates every result, and an infinite scale maps a
        # finite value to zero with no way back. The log-determinant is
        # non-finite either way.
        if not bool(np.all(np.isfinite(values))):
            where = "is not finite" if array.ndim == 0 else "has a non-finite entry"
            raise ValueError(
                f"StateAffine.from_scales: scale for {name!r} {where}, so the "
                "transform would not be invertible."
            )


def _field_mask(mask: Any | None, point: Any, samples: Array) -> Array | None:
    """Boolean wet-cell array for one field, broadcast against ``samples``."""
    if mask is None:
        return None
    wet = jnp.asarray(mask.wet(at=point), dtype=bool)
    return jnp.broadcast_to(wet, jnp.shape(samples))


def _masked_moments(
    samples: Array,
    wet: Array | None,
    *,
    axis: int | tuple[int, ...],
    eps: float,
) -> tuple[Array, Array]:
    """``(mean, std)`` over ``axis``, excluding dry cells, floored at ``eps``.

    Mirrors ``gridax.masked_moments``. Dry cells return ``(0, 1)``
    so that ``(x - loc) / scale`` leaves them untouched, and the floor
    is applied to the *variance* as ``eps**2`` rather than to the
    standard deviation: the value is identical, but ``sqrt`` has an
    infinite derivative at zero, so flooring afterwards would return a
    NaN gradient for a constant field.
    """
    # At least float32, whatever the samples are. ``float16`` saturates
    # at 65504, so a count over a 256x256 field overflows to infinity
    # and every mean it divides collapses silently to zero; the same
    # overflow corrupts the variance denominator.
    dtype = jnp.promote_types(jnp.asarray(samples).dtype, jnp.float32)
    if wet is None:
        count = jnp.asarray(
            math.prod(
                jnp.shape(samples)[a]
                for a in (axis if isinstance(axis, tuple) else (axis,))
            ),
            dtype=dtype,
        )
        safe = jnp.asarray(samples, dtype=dtype)
    else:
        safe = jnp.where(wet, samples, 0.0).astype(dtype)
        count = jnp.sum(wet.astype(dtype), axis=axis)

    empty = count == 0
    mean = jnp.where(
        empty, 0.0, jnp.sum(safe, axis=axis) / jnp.where(empty, 1.0, count)
    )

    dev = safe - jnp.expand_dims(mean, axis)
    if wet is not None:
        dev = jnp.where(wet, dev, 0.0)
    var = jnp.sum(dev**2, axis=axis) / jnp.where(empty, 1.0, count)

    # The doubled ``where`` keeps the zero away from ``sqrt`` on the
    # backward pass — its derivative there is infinite, and a constant
    # field is exactly what ``eps`` exists for — while the outer one
    # restores the exact value on the forward pass. The floor then goes
    # on the standard deviation itself, not on the variance as
    # ``eps**2``: squaring underflows for a small floor (``1e-30``
    # squares to ``1e-60``, which is zero in float32), putting back the
    # zero scale the floor is there to prevent.
    positive = var > 0.0
    std = jnp.where(positive, jnp.sqrt(jnp.where(positive, var, 1.0)), 0.0)
    std = jnp.maximum(std, eps)

    return jnp.where(empty, 0.0, mean), jnp.where(empty, 1.0, std)
