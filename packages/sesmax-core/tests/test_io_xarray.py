"""Round trips through ``sesmax_core.io`` on states defined here and on Lorenz-96.

somax's own suite (``tests/test_io_xarray.py`` at 9cb19b3) runs on ocean
states and moves with them. These check the same contracts in the core:
dimension conventions, round trips, Zarr persistence, the auto-recovery
allowlist, and reading stores written by somax.
"""

from __future__ import annotations

import subprocess
import sys

import jax.numpy as jnp
import numpy as np
import pytest
import xarray as xr
from jaxtyping import Array

from sesmax_core import State
from sesmax_core.component import Labelled, Layout
from sesmax_core.io import (
    append_to_dataset,
    apply_layout,
    dataset_to_state,
    load_dataset,
    match_layout,
    save_dataset,
    snapshots_to_dataset,
    state_to_dataset,
)
from sesmax_testing import L96State, L96TState


class Surface(State):
    eta: Array


class Layered(State):
    h: Array
    u: Array


def test_lorenz96_round_trips_and_recovers_its_class():
    state = L96State(x=jnp.arange(8.0))
    ds = state_to_dataset(state)
    assert ds.attrs["state_module"] == "sesmax_testing._src.toys.lorenz96"
    back = dataset_to_state(ds)
    assert type(back) is L96State
    np.testing.assert_array_equal(back.x, state.x)


def test_a_state_of_two_sizes_round_trips(tmp_path):
    """The slow and the fast ring of the two-tier Lorenz-96 have dims of their own."""
    state = L96TState(x=jnp.arange(4.0), y=jnp.arange(12.0))
    path = tmp_path / "state.zarr"
    save_dataset(state_to_dataset(state, time=2.0), path)
    ds = load_dataset(path)
    assert ds["x"].dims == ("time", "x_x")
    assert ds["y"].dims == ("time", "y_x")
    back = dataset_to_state(ds)
    np.testing.assert_array_equal(back.x, state.x)
    np.testing.assert_array_equal(back.y, state.y)
    stacked = L96TState(x=jnp.ones((3, 4)), y=jnp.ones((3, 12)))
    snapshots = snapshots_to_dataset(stacked, jnp.arange(3.0))
    assert snapshots["y"].dims == ("time", "y_x")


def test_dims_follow_the_conventions():
    surface = state_to_dataset(Surface(eta=jnp.zeros((3, 4))))
    layered = state_to_dataset(Layered(h=jnp.zeros((2, 3, 4)), u=jnp.zeros((2, 3, 4))))
    assert surface["eta"].dims == ("y", "x")
    assert layered["h"].dims == ("layer", "y", "x")


def test_explicit_class_round_trip_for_a_local_state():
    state = Layered(h=jnp.ones((2, 3, 4)), u=2.0 * jnp.ones((2, 3, 4)))
    back = dataset_to_state(state_to_dataset(state), Layered)
    np.testing.assert_array_equal(back.u, state.u)


def test_snapshots_prepend_time_and_select_by_index():
    snaps = Surface(eta=jnp.stack([jnp.full((3, 4), float(k)) for k in range(3)]))
    ds = snapshots_to_dataset(snaps, np.array([0.0, 1.0, 2.0]))
    assert ds["eta"].dims == ("time", "y", "x")
    first = dataset_to_state(ds, Surface, time_index=0)
    np.testing.assert_array_equal(first.eta, 0.0)


def test_zarr_save_and_load_round_trip(tmp_path):
    state = L96State(x=jnp.linspace(-1.0, 1.0, 6))
    save_dataset(state_to_dataset(state), tmp_path / "state.zarr")
    back = dataset_to_state(load_dataset(tmp_path / "state.zarr").load())
    np.testing.assert_allclose(back.x, state.x)


def test_a_foreign_state_module_is_refused():
    ds = state_to_dataset(L96State(x=jnp.zeros(4)))
    ds.attrs["state_module"] = "os"
    with pytest.raises(ValueError, match="allowlisted"):
        dataset_to_state(ds)


def test_a_store_written_by_somax_loads_as_the_sesmax_class():
    """somax recorded ``somax._src.models.lorenz96``; sesmax reads it."""
    ds = state_to_dataset(L96State(x=jnp.arange(4.0)))
    ds.attrs["state_module"] = "somax._src.models.lorenz96"
    back = dataset_to_state(ds)
    assert type(back) is L96State


def test_a_somax_state_with_no_sesmax_home_says_so():
    ds = state_to_dataset(L96State(x=jnp.zeros(4)))
    ds.attrs["state_module"] = "somax._src.models.qg.barotropic"
    ds.attrs["state_class"] = "BarotropicQGState"
    with pytest.raises(ValueError, match="Pass state_class"):
        dataset_to_state(ds)


@pytest.mark.parametrize(
    ("code", "extra"),
    [
        (
            "from sesmax_core.io import state_to_dataset\n"
            "from sesmax_testing import L96State\n"
            "import jax.numpy as jnp\n"
            "state_to_dataset(L96State(x=jnp.zeros(2)))\n",
            "sesmax-core[xarray]",
        ),
    ],
)
def test_missing_extra_is_named(code, extra):
    blocked = "xarray"
    script = (
        "import sys\n"
        f"sys.modules[{blocked!r}] = None\n"
        "try:\n"
        + "".join(f"    {line}\n" for line in code.splitlines())
        + "except ImportError as err:\n"
        "    print(err)\n"
        "else:\n"
        "    raise SystemExit('ran without the extra')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )
    assert extra in result.stdout, result.stdout


def _layered_layout() -> Layout:
    """Three cells between two ghosts, and four faces before one."""
    metres = {"units": "m"}
    return Layout(
        fields={
            "h": Labelled(("layer", "y", "x"), metres),
            "u": Labelled(("layer", "y", "x_u"), {"units": "m s-1"}),
        },
        coords={
            "x": Labelled(("x",), metres, np.arange(5) - 0.5),
            "x_u": Labelled(("x_u",), metres, np.arange(5.0)),
        },
        ghosts={"x": (1, 1), "x_u": (0, 1)},
    )


def test_a_layout_names_the_points_and_leaves_the_ghosts_out(tmp_path):
    state = Layered(h=jnp.ones((2, 3, 5)), u=2.0 * jnp.ones((2, 3, 5)))
    for step in range(2):
        ds = apply_layout(
            state_to_dataset(state, time=float(step)), _layered_layout(), ghosts=False
        )
        if step == 0:
            save_dataset(ds, tmp_path / "s.zarr")
        else:
            append_to_dataset(ds, tmp_path / "s.zarr")
    back = load_dataset(tmp_path / "s.zarr")
    assert dict(back.sizes) == {"time": 2, "layer": 2, "y": 3, "x": 3, "x_u": 4}
    assert back["x"].values.tolist() == [0.5, 1.5, 2.5]
    assert back["u"].attrs["units"] == "m s-1"
    # the ghosts come back as zeros, on the side they were
    padded = dataset_to_state(back, Layered)
    assert padded.h[0, 0].tolist() == [0.0, 1.0, 1.0, 1.0, 0.0]
    assert padded.u[0, 0].tolist() == [2.0, 2.0, 2.0, 2.0, 0.0]


def test_a_layout_with_ghosts_is_read_back_as_it_was():
    state = Layered(h=jnp.arange(30.0).reshape(2, 3, 5), u=jnp.ones((2, 3, 5)))
    ds = apply_layout(state_to_dataset(state, time=0.0), _layered_layout())
    assert ds["x"].size == 5
    np.testing.assert_array_equal(dataset_to_state(ds, Layered).h, state.h)


def test_older_snapshots_take_the_layout_of_later_ones():
    state = Layered(h=jnp.arange(30.0).reshape(2, 3, 5), u=jnp.ones((2, 3, 5)))
    old = state_to_dataset(state, time=0.0)
    new = apply_layout(
        state_to_dataset(state, time=1.0), _layered_layout(), ghosts=False
    )
    matched = match_layout(old, new)
    xr.testing.assert_equal(
        matched.isel(time=0, drop=True), new.isel(time=0, drop=True)
    )
    assert matched["time"].values.tolist() == [0.0]
    assert match_layout(new, new) is new
    # so a run before that one is matched too
    assert match_layout(old, matched).sizes == new.sizes
