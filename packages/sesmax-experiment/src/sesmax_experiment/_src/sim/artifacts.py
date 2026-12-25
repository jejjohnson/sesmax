"""What a run writes: snapshots, the final state, metrics and a manifest."""

from __future__ import annotations

import dataclasses
import json
import shutil
from pathlib import Path
from typing import Any

import jax
import numpy as np
from pipekit_experiment import provenance
from pipekit_ops.saving import sha256_hex, stable_json

from sesmax_core import io
from sesmax_core.component import Layout
from sesmax_core.fields import is_field, values
from sesmax_experiment._src.run.frame import ChunkFrame
from sesmax_experiment._src.sim.spec import RunSpec


#: The libraries whose versions decide a run's numbers.
_LIBRARIES = (
    "sesmax-experiment",
    "sesmax-core",
    "sesmax-ocean",
    "jax",
    "diffrax",
    "equinox",
    "gridax",
    "pipekit-ops",
    "pipekit-cycle",
)


def run_attrs(
    spec: RunSpec, *, mode: str, coordinates: str, t0: float
) -> dict[str, Any]:
    """The attributes that say where a store came from, numbers as numbers.

    Args:
        spec: The spec of the run.
        mode: ``"simulate"``, ``"spinup"`` or ``"restart"``.
        coordinates: ``"si"`` or ``"nondimensional"``. The class of a state is the
            same either way, so a restart reads this to know its units.
        t0: The start of the run, later than the spec's if it is a restart.

    Returns:
        The attributes.
    """
    times = spec.timestepping
    return {
        "sesmax_sim_mode": mode,
        "sesmax_coordinates": coordinates,
        "scenario_name": spec.scenario.name,
        "model_name": spec.model.name,
        "t0": float(t0),
        "t1": float(times.t1),
        "dt": float(times.dt),
        "save_interval": float(times.save_interval),
    }


class SnapshotStore:
    """Streams snapshots to a partial store, and names it when the run succeeds.

    A run that fails leaves ``snapshots.partial.zarr`` for inspection, and no
    ``snapshots.zarr``.

    Args:
        output_dir: The directory of the run.
        attrs: The attributes of the store.
        name: The name of the store, ``<name>.zarr``.
        layout: The layout of the state, or ``None`` for dims named by rank. With one
            the snapshots are written without their ghosts.
    """

    def __init__(
        self,
        output_dir: Path,
        attrs: dict[str, Any],
        name: str = "snapshots",
        layout: Layout | None = None,
    ) -> None:
        self.path = output_dir / f"{name}.zarr"
        self.partial = output_dir / f"{name}.partial.zarr"
        self.attrs = attrs
        self.layout = layout
        self._started = False
        for stale in (self.path, self.partial):
            if stale.exists():
                shutil.rmtree(stale)

    def __call__(self, frame: ChunkFrame) -> None:
        """Append one snapshot."""
        ds = io.state_to_dataset(frame.state, time=frame.info.t1)
        if self.layout is not None:
            ds = io.apply_layout(ds, self.layout, ghosts=False)
        self.append(ds)

    def append(self, ds: Any) -> None:
        """Append a dataset with one time, with the attributes of the store."""
        ds = ds.assign_attrs(self.attrs)
        if self._started:
            io.append_to_dataset(ds, self.partial)
        else:
            io.save_dataset(ds, self.partial, mode="w")
            self._started = True

    def finish(self) -> Path | None:
        """Give the store its name, a new one, so nothing is overwritten.

        A store that took no snapshot (a restart stopped before its first save)
        was never opened: it is left absent, and ``None`` is returned.
        """
        if not self.partial.exists():
            return None
        self.partial.rename(self.path)
        return self.path


def state_dataset(
    state: Any, *, time: float, attrs: dict[str, Any], layout: Layout | None
) -> Any:
    """A state to restart from, with its ghosts, so that the restart is exact.

    Args:
        state: The state.
        time: Its time.
        attrs: The attributes of the store.
        layout: The layout of the state, or ``None`` for dims named by rank.

    Returns:
        An ``xarray.Dataset`` with one time.
    """
    ds = io.state_to_dataset(state, time=time, attrs=attrs)
    return ds if layout is None else io.apply_layout(ds, layout)


#: The dims of a field by its rank, as ``sesmax_core.io`` names those of a state.
_DIMS = {0: (), 1: ("x",), 2: ("y", "x"), 3: ("layer", "y", "x")}


def means_dataset(means: dict[str, Any], *, time: float, start: float) -> Any:
    """The means of one window, at the time it ends.

    A mean's dims are named by its rank, as those of a state (``x``; ``y, x``;
    ``layer, y, x``), so means of the same grid share them. When two means give
    one of these names different sizes (a field with its ghost ring and an
    interior diagnostic, or a per-layer vector and a 1-D field), every mean that
    uses that name takes dims of its own instead, ``<mean>_<dim>``. The rule
    depends only on the shapes, so each window of a run names them alike.

    Args:
        means: ``name -> mean``, each an array.
        time: The end of the window, the time of its snapshot.
        start: Its start.

    Returns:
        An ``xarray.Dataset`` with one time, and the start of the window as the
        coordinate ``window_start``.
    """
    import xarray as xr

    arrays = {name: np.asarray(value) for name, value in means.items()}
    data = {
        name: (("time", *dims), arrays[name][None])
        for name, dims in _named_dims(arrays).items()
    }
    coords = {"time": ("time", [float(time)]), "window_start": ("time", [start])}
    return xr.Dataset(data, coords=coords)


def _named_dims(arrays: dict[str, np.ndarray]) -> dict[str, tuple[str, ...]]:
    """The dims of each array: by its rank, or ``<name>_<dim>`` where sizes clash."""
    shared = {
        name: _DIMS.get(array.ndim, tuple(f"{name}_{i}" for i in range(array.ndim)))
        for name, array in arrays.items()
    }
    sizes: dict[str, set[int]] = {}
    for name, dims in shared.items():
        for dim, size in zip(dims, arrays[name].shape, strict=True):
            sizes.setdefault(dim, set()).add(size)
    return {
        name: (
            tuple(f"{name}_{dim}" for dim in dims)
            if any(len(sizes[dim]) > 1 for dim in dims)
            else dims
        )
        for name, dims in shared.items()
    }


def output_dataset(named: dict[str, Any], *, time: float) -> Any:
    """The fields and the observables of one write of ``output.zarr``.

    The dims are named as those of :func:`means_dataset`, so the variables of one
    grid share them, and a variable that is a `gridax.CField` keeps its point in
    the attributes that ``sesmax_core.io`` writes for a field of a state
    (``cfield_dims``, ``cfield_loc``).

    Args:
        named: ``name -> value``, each an array or a `gridax.CField`.
        time: The time of the write.

    Returns:
        An ``xarray.Dataset`` with one time.
    """
    import xarray as xr

    arrays = {name: np.asarray(values(value)) for name, value in named.items()}
    data = {
        name: (("time", *dims), arrays[name][None], _point(named[name]))
        for name, dims in _named_dims(arrays).items()
    }
    return xr.Dataset(data, coords={"time": ("time", [float(time)])})


def _point(value: Any) -> dict[str, str]:
    """The dims and the point of a `gridax.CField`, as ``sesmax_core.io`` keeps them."""
    if not is_field(value):
        return {}
    return {"cfield_dims": " ".join(value.dims), "cfield_loc": str(value.loc)}


def flat_diagnostics(diagnostics: Any) -> dict[str, float]:
    """The numbers of a ``Diagnostics``, for a metrics file.

    A number keeps its name, a short vector becomes ``<field>_layer_<i>``, and a
    larger array its mean, maximum and minimum.

    Args:
        diagnostics: A dataclass of arrays, or anything else for no numbers.

    Returns:
        ``name -> number``.
    """
    out: dict[str, float] = {}
    if not dataclasses.is_dataclass(diagnostics):
        return out
    for field in dataclasses.fields(diagnostics):
        value = getattr(diagnostics, field.name)
        try:
            array = np.asarray(values(value))
            if array.dtype.kind not in "biuf":
                continue
        except (TypeError, ValueError):
            continue
        array = array.astype(np.float64)  # a mean overflows sooner in float32
        if array.ndim == 0:
            out[field.name] = float(array)
        elif array.ndim == 1 and array.size <= 16:
            for i, number in enumerate(array.tolist()):
                out[f"{field.name}_layer_{i}"] = float(number)
        else:
            out[f"{field.name}_mean"] = float(array.mean())
            out[f"{field.name}_max"] = float(array.max())
            out[f"{field.name}_min"] = float(array.min())
    return out


def write_json(path: Path, data: dict[str, Any]) -> Path:
    """Write a mapping as sorted, indented JSON."""
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    return path


def code_provenance() -> dict[str, Any]:
    """The code of a run, to be read when it starts: a checkout can move meanwhile."""
    return provenance(_LIBRARIES, repo=Path(__file__).resolve().parent)


def manifest(
    spec: RunSpec,
    *,
    code: dict[str, Any],
    mode: str,
    status: str,
    reason: str | None,
    t0: float,
    t1: float,
    wall_seconds: float,
    numerics: dict[str, Any],
    parent: dict[str, Any] | None = None,
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """What it takes to run this again, and to read its numbers.

    Args:
        spec: The spec of the run.
        code: What :func:`code_provenance` gave when the run started.
        mode: ``"simulate"``, ``"spinup"`` or ``"restart"``.
        status: ``"finished"`` or ``"stopped"``.
        reason: Why it stopped, or ``None``.
        t0: Where it started.
        t1: Where it finished or stopped.
        wall_seconds: How long it took.
        numerics: What the component says of the model's numerics; two runs that
            differ only in a filter strength can give different results.
        parent: The run a restart continues: ``path`` (its directory, relative to
            this run's), ``config_sha256``, ``step`` (the chunks of the whole run
            before the restart) and ``t`` (its time); ``None`` for a run from the
            initial condition.
        options: What was given beside the spec and cuts the run into chunks:
            ``diagnostics_per_save`` and ``checkpointing`` (``due``,
            ``keep_last``, ``keep_every``, or ``None``).

    Returns:
        A mapping that JSON can hold.
    """
    return {
        "mode": mode,
        "status": status,
        "reason": reason,
        "versions": code["packages"],
        "x64_enabled": bool(jax.config.read("jax_enable_x64")),
        "platform": jax.default_backend(),
        "python": code["python"],
        "device_count": jax.device_count(),
        "config_sha256": sha256_hex(stable_json(spec.to_dict())),
        "t0": t0,
        "t1": t1,
        "dt": spec.timestepping.dt,
        "wallclock_seconds": wall_seconds,
        "numerics": numerics,
        "parent": parent,
        "options": options or {},
        "git_commit": code["git_commit"],
        "git_dirty": code["git_dirty"],
    }
