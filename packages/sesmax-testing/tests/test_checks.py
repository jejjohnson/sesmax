"""The model checks: they pass on correct models and fail on broken ones.

The cases are the linear shallow-water toy on 32 x 24 cells and Lorenz-96 with
40 variables, from one random state in float64.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gridax import CField, Mask2D, area_sum

import sesmax_testing as sxt
from sesmax_core import Model


SHAPE = (26, 34)


def _energy(model: Any, state: Any) -> Any:
    """E = 1/2 sum (g h^2 + H0 (u^2 + v^2)) dA, which the toy conserves without drag."""
    density = model.consts.gravity * state.h**2 + model.consts.H0 * (
        state.u**2 + state.v**2
    )
    return area_sum(0.5 * density, model.grid)


def _toy(bc: str = "periodic", **kwargs: Any) -> sxt.Case:
    rng = np.random.default_rng(0)
    with jax.enable_x64(True):
        model = sxt.LinearShallowWater2D.create(
            nx=32, ny=24, Lx=1e6, Ly=8e5, bc=bc, **kwargs
        )
        h, u, v = rng.normal(size=(3, *SHAPE))
        state = sxt.LinearSW2DState(
            h=jnp.asarray(h), u=jnp.asarray(0.1 * u), v=jnp.asarray(0.1 * v)
        )
    return sxt.Case(
        name=f"toy-{bc}",
        model=model,
        state=state,
        dt=600.0,
        invariants={"mass": lambda m, x: area_sum(x.h, m.grid), "energy": _energy},
        periodic=("y", "x") if bc == "periodic" else (),
    )


def _lorenz(model: Model | None = None) -> sxt.Case:
    with jax.enable_x64(True):
        x = jnp.asarray(np.random.default_rng(0).normal(size=40))
    return sxt.Case(
        name="lorenz96",
        model=sxt.Lorenz96.create() if model is None else model,
        state=sxt.L96State(x=x),
        dt=0.01,
        periodic=("x",),
        axes=("x",),
        ghosts=0,
    )


class _ForcedOnce(Model):
    """Lorenz-96 with the forcing doubled at the first variable: a special cell."""

    inner: Model

    def vector_field(self, t: Any, state: Any, args: Any = None) -> Any:
        """The tendency, with F added again at index 0."""
        tendency = self.inner.vector_field(t, state, args)
        return sxt.L96State(x=tendency.x.at[0].add(8.0))

    def apply_boundary_conditions(self, state: Any) -> Any:
        """The ring has no boundary."""
        return state


class _HalvesAColumn(Model):
    """The toy, with a fill that halves one column of u: no projection."""

    inner: Model

    def vector_field(self, t: Any, state: Any, args: Any = None) -> Any:
        """The toy's tendency."""
        return self.inner.vector_field(t, state, args)

    def apply_boundary_conditions(self, state: Any) -> Any:
        """The toy's fill, then u in the fifth column halved."""
        filled = self.inner.apply_boundary_conditions(state)
        return sxt.LinearSW2DState(
            h=filled.h, u=filled.u.at[:, 5].multiply(0.5), v=filled.v
        )


class _DropsTheVelocity(Model):
    """A tendency that returns the height alone: not the structure of the state."""

    inner: Model

    def vector_field(self, t: Any, state: Any, args: Any = None) -> Any:
        """The height tendency, without the velocities."""
        return {"h": self.inner.vector_field(t, state, args).h}

    def apply_boundary_conditions(self, state: Any) -> Any:
        """The toy's fill."""
        return self.inner.apply_boundary_conditions(state)


def test_a_report_prints_and_raises_with_its_numbers() -> None:
    report = sxt.Report("conservation:mass", "toy", 2.5e-3, 1e-14)
    assert not report.passed
    assert str(report) == "conservation:mass on toy: 2.500e-03 > 1e-14, FAILED"
    with pytest.raises(AssertionError, match=r"2\.500e-03 > 1e-14"):
        report.raise_if_failed()
    sxt.Report("translation", "toy", 0.0, 1e-13).raise_if_failed()
    assert not sxt.Report("translation", "toy", float("nan"), 1e-13).passed


def test_a_case_refuses_a_mask_without_land() -> None:
    case = _toy()
    with pytest.raises(ValueError, match="no dry interior cell"):
        sxt.Case(
            name="all water",
            model=case.model,
            state=case.state,
            dt=1.0,
            mask=Mask2D.from_mask(np.ones(SHAPE, dtype=bool)),
        )
    wet = np.ones(SHAPE, dtype=bool)
    wet[8:13, 14:20] = False
    sxt.Case(
        name="island",
        model=case.model,
        state=case.state,
        dt=1.0,
        mask=Mask2D.from_mask(wet),
    )


def test_a_case_refuses_a_periodic_axis_it_does_not_have() -> None:
    case = _toy()
    with pytest.raises(ValueError, match="not in axes"):
        sxt.Case(name="z", model=case.model, state=case.state, dt=1.0, periodic=("z",))


@pytest.mark.slow
def test_the_toy_conserves_mass_and_energy() -> None:
    for report in sxt.conservation(_toy()):
        report.raise_if_failed()


@pytest.mark.slow
def test_bottom_drag_breaks_the_energy_but_not_the_mass() -> None:
    mass, energy = sxt.conservation(_toy(bottom_drag=1e-5))
    mass.raise_if_failed()
    assert energy.value > 1e-4


def test_a_ring_is_translation_invariant() -> None:
    sxt.translation(_lorenz()).raise_if_failed()


def test_a_special_cell_breaks_translation() -> None:
    report = sxt.translation(_lorenz(_ForcedOnce(sxt.Lorenz96.create())))
    assert report.value > 0.01


@pytest.mark.slow
def test_the_periodic_toy_is_translation_invariant() -> None:
    sxt.translation(_toy()).raise_if_failed()


def test_translation_needs_a_periodic_axis_and_no_mask() -> None:
    with pytest.raises(ValueError, match="no periodic axis"):
        sxt.translation(_toy("wall"))
    case = _toy()
    wet = np.ones(SHAPE, dtype=bool)
    wet[8:13, 14:20] = False
    masked = sxt.Case(
        name="island",
        model=case.model,
        state=case.state,
        dt=1.0,
        periodic=("y", "x"),
        mask=Mask2D.from_mask(wet),
    )
    with pytest.raises(ValueError, match="mask"):
        sxt.translation(masked)


@pytest.mark.slow
def test_a_run_of_the_toy_between_walls_keeps_its_boundary_conditions() -> None:
    """The linear toy had flow through two walls until #202 was fixed."""
    interior, ghosts = sxt.boundary(_toy("wall"))
    interior.raise_if_failed()
    ghosts.raise_if_failed()
    assert set(interior.detail) == {"h", "u", "v"}


@pytest.mark.slow
def test_a_fill_that_is_not_a_projection_fails_the_boundary_check() -> None:
    case = _toy("wall")
    broken = sxt.Case(
        name="halves", model=_HalvesAColumn(case.model), state=case.state, dt=600.0
    )
    interior, _ = sxt.boundary(broken)
    assert interior.detail["u"] > 0.01
    assert interior.detail["h"] == 0.0


@pytest.mark.slow
@pytest.mark.parametrize("located", [False, True], ids=["arrays", "cfields"])
def test_the_toy_keeps_the_contract(located: bool) -> None:
    case = _toy()
    if located:
        state = sxt.LinearSW2DState(
            h=CField(case.state.h, ("y", "x"), loc="T"),
            u=CField(case.state.u, ("y", "x"), loc="U"),
            v=CField(case.state.v, ("y", "x"), loc="V"),
        )
        case = sxt.Case(name="located", model=case.model, state=state, dt=600.0)
    report = sxt.contract(case)
    report.raise_if_failed()
    assert report.detail == {"structure": 0.0, "jax": 0.0, "located": 0.0}


@pytest.mark.slow
def test_a_tendency_of_another_structure_breaks_the_contract() -> None:
    case = _toy()
    broken = sxt.Case(
        name="drops", model=_DropsTheVelocity(case.model), state=case.state, dt=600.0
    )
    report = sxt.contract(broken)
    assert not report.passed
    assert report.detail["structure"] == 1.0
    assert "structure" in report.note


@pytest.mark.slow
def test_a_run_matches_its_stored_reference(tmp_path) -> None:
    case = _toy()
    stored = sxt.store_reference(case, tmp_path / "toy.npz")
    sxt.reference(case, stored).raise_if_failed()
    other = sxt.Case(
        name="faster",
        model=sxt.LinearShallowWater2D.create(nx=32, ny=24, Lx=1e6, Ly=8e5, f0=2e-4),
        state=case.state,
        dt=600.0,
    )
    assert sxt.reference(other, stored).value > 1e-6


def test_the_checks_of_a_case() -> None:
    derivatives = (sxt.adjoint, sxt.gradient)
    assert sxt.checks_for(_lorenz()) == (
        sxt.translation,
        sxt.boundary,
        sxt.contract,
        *derivatives,
    )
    assert sxt.checks_for(_toy()) == (
        sxt.conservation,
        sxt.translation,
        sxt.boundary,
        sxt.contract,
        *derivatives,
    )
    assert sxt.checks_for(_toy("wall"))[0] is sxt.conservation
    assert [sxt.run_id(x) for x in (sxt.boundary, _lorenz())] == [
        "boundary",
        "lorenz96",
    ]


@pytest.mark.slow
def test_check_all_runs_every_check_of_a_ring() -> None:
    reports = sxt.check_all(_lorenz())
    assert [report.check for report in reports] == [
        "translation",
        "boundary:interior",
        "boundary:ghosts",
        "contract",
        "adjoint",
        "gradient",
    ]
    for report in reports:
        report.raise_if_failed()
