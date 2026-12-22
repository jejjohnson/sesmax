"""The ocean models as sums of terms give the tendencies they gave before.

sesmax#266 split each model's ``vector_field`` into its resolved dynamics, the
wind, the drag and the viscosity. ``tests/reference/terms.npz`` holds what the
monolithic ``vector_field`` of each model computed before the split (commit
55cc7bb), on a random state with every friction on, through ``create`` and
through each scenario that runs without data
(``tests/reference/make_term_reference.py``). The tendencies of the layered
shallow-water models are those of after sesmax#442, which corrected their pressure
on purpose. The sum has to give it to a
relative 1e-12 in float64; `SphericalQG` solves for its streamfunction to a
tolerance, so it is held to 1e-9, as in its somax check, and the tendency of
`ReparameterizedQG` is a small difference of balanced terms, so it is held to 1e-10.
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sesmax_core.terms import Sum
from sesmax_ocean.qg import ReparameterizedQG
from sesmax_ocean.spherical import SphericalQG


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "support"))

from make_term_reference import (
    OUT,
    create_cases,
    scenario_cases,
    state_class,
)
from reference import RENAMED_FIELDS


def _reference() -> dict[str, dict[str, dict[str, np.ndarray]]]:
    tree: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    with np.load(OUT) as arrays:
        for key in arrays.files:
            case, kind, field = key.split("|")
            field = RENAMED_FIELDS.get(field, field)
            tree.setdefault(case, {}).setdefault(kind, {})[field] = arrays[key]
    return tree


REFERENCE = _reference()
CASES = {**create_cases(), **scenario_cases()}


def _build(case: str) -> tuple[Any, Any]:
    """The model of a case and the state the reference was computed on."""
    built = CASES[case]()
    model = built[0] if isinstance(built, tuple) else built
    fields = {k: jnp.asarray(v) for k, v in REFERENCE[case]["state"].items()}
    return model, state_class(model)(**fields)


@eqx.filter_jit
def _tendency(model: Any, state: Any) -> Any:
    return model.vector_field(0.0, state)


def test_every_model_is_compared() -> None:
    """Each of the seven models has cases, and every stored case still builds."""
    assert set(REFERENCE) <= set(CASES)
    families = {case.split("-")[0] for case in REFERENCE if "scenario" not in case}
    assert len(families) == 7, families


@pytest.mark.parametrize("case", sorted(REFERENCE))
def test_tendency_is_unchanged(case: str) -> None:
    """The sum of the terms gives the monolithic tendency of before."""
    with jax.enable_x64(True):
        model, state = _build(case)
        tendency = _tendency(model, state)
        rtol = {SphericalQG: 1e-9, ReparameterizedQG: 1e-10}.get(type(model), 1e-12)
        for name, expected in REFERENCE[case]["tendency"].items():
            got = np.asarray(getattr(tendency, name))
            assert got.dtype == expected.dtype == np.float64
            scale = np.abs(expected).max()
            assert np.abs(got - expected).max() <= rtol * scale, (case, name)


@pytest.mark.parametrize(
    "case",
    [
        "barotropic_qg-island",
        "baroclinic_qg-island",
        "reparameterized_qg-island",
        "nonlinear_sw-wall-island",
        "multilayer_sw-wall-island",
        "spherical_qg-island",
        "spherical_sw-island",
    ],
)
def test_every_term_counts(case: str) -> None:
    """The model's ``terms`` are four summands, and each changes the tendency."""
    with jax.enable_x64(True):
        model, state = _build(case)
        inner = model.swm if isinstance(model, ReparameterizedQG) else model
        terms = model.terms
        assert isinstance(terms, Sum)
        assert len(terms.terms) == 4
        assert {type(inner.wind).__name__, type(inner.drag).__name__} <= {
            type(term).__name__ for term in terms.terms
        }
        for term in terms.terms:
            part = eqx.filter_jit(lambda term, state: term(0.0, state))(term, state)
            size = sum(float(jnp.abs(x).max()) for x in jax.tree.leaves(part))
            assert size > 0.0, (case, type(term).__name__)


def test_a_law_is_replaced_by_one_property() -> None:
    """A subclass that overrides ``drag`` changes the drag and nothing else."""
    from sesmax_ocean.qg import BarotropicQG
    from sesmax_ocean.terms import BottomDrag

    class DragsTheAnomaly(BarotropicQG):
        @property
        def drag(self) -> BottomDrag:
            return BottomDrag(self.params.bottom_drag, fields=("potential_vorticity",))

    with jax.enable_x64(True):
        model, state = _build("barotropic_qg-open")
        other = DragsTheAnomaly(
            **{f.name: getattr(model, f.name) for f in dataclasses.fields(model)}
        )
        expected = (
            model.vector_field(0.0, state).potential_vorticity
            - model.drag(0.0, state).potential_vorticity
            - model.params.bottom_drag * state.potential_vorticity
        )
        np.testing.assert_allclose(
            other.vector_field(0.0, state).potential_vorticity,
            expected,
            rtol=0.0,
            atol=1e-18,
        )


@pytest.mark.slow
@pytest.mark.parametrize("case", ["barotropic_qg-open", "baroclinic_qg-open"])
def test_vector_field_inverts_once(case: str) -> None:
    """The dynamics and the drag share one inversion of ``q``.

    ``jit`` merges two inversions of the same ``q`` on the way forward, but
    ``jax.grad`` keeps both, which made the gradient of the tendency some 40%
    slower.
    """
    model, state = _build(case)
    calls: list[int] = []

    class Counting(type(model)):  # type: ignore[misc]
        def _invert_pv(self, q: Any) -> Any:
            calls.append(1)
            return super()._invert_pv(q)

    counting = Counting(
        **{f.name: getattr(model, f.name) for f in dataclasses.fields(model)}
    )
    assert float(jnp.abs(counting.drag(0.0, state).potential_vorticity).max()) > 0.0
    calls.clear()
    counting.vector_field(0.0, state)
    assert len(calls) == 1


def test_an_implicit_summand_is_refused() -> None:
    """The models integrate their sum explicitly, so an implicit label is refused.

    ``build_terms`` wraps the whole ``vector_field`` in one ``ODETerm``; without
    the check, ``implicit(super().viscosity)`` would be integrated explicitly.
    """
    from sesmax_core.terms import Term, implicit
    from sesmax_ocean.qg import BarotropicQG

    class ImplicitViscosity(BarotropicQG):
        @property
        def viscosity(self) -> Term:
            return implicit(super().viscosity)

    model = BarotropicQG.create(nx=8, ny=8)
    model.build_terms()
    other = ImplicitViscosity(
        **{f.name: getattr(model, f.name) for f in dataclasses.fields(model)}
    )
    with pytest.raises(NotImplementedError, match="implicit summand"):
        other.build_terms()
