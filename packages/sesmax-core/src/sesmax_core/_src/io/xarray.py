"""xarray + zarr IO for sesmax model states and snapshots.

Provides round-trippable conversion between sesmax ``State`` instances
(equinox modules with ``Float[Array, ...]`` fields) and self-describing
xarray ``Dataset`` objects, plus zarr-backed save/load helpers.

The functions here are the canonical persistence layer for the sesmax
simulation runner. They are also used by the ``somax-sim`` CLI for
restart artifacts and snapshot output.

Conventions
-----------
- 1D arrays use dim ``("x",)``
- 2D arrays use dims ``("y", "x")``
- 3D arrays (multilayer) use dims ``("layer", "y", "x")``
- Where two fields give one of these names different sizes, every field that
  uses the name takes dims of its own instead, ``<field>_<dim>``
- Time-stacked snapshots prepend a ``"time"`` dimension
- Dataset attrs always carry ``state_class`` (qualname) and
  ``state_module`` so :func:`dataset_to_state` can auto-recover the
  target class without an explicit argument.
- :func:`apply_layout` puts the dimensions, coordinates and units of a
  model's :class:`~sesmax_core.component.Layout` in place of the names by rank
"""

from __future__ import annotations

import dataclasses
import importlib
import importlib.util
from pathlib import Path
from typing import TYPE_CHECKING, Any

import jax.numpy as jnp
import numpy as np
from gridax import CField
from jaxtyping import Array

from sesmax_core._src.fields import is_field, values


if TYPE_CHECKING:
    import xarray as xr

    from sesmax_core._src.layout import Labelled, Layout
    from sesmax_core._src.types import State


#: The version of what :func:`apply_layout` writes, the attribute ``LAYOUT_ATTR`` of
#: a dataset. A store without one has dims named by rank, and its ghosts.
LAYOUT_VERSION = 1
LAYOUT_ATTR = "sesmax_io_version"
#: The attribute of a variable without its ghosts: how many are gone before and after
#: each dim but the time, in one flat list.
_REMOVED = "ghosts_removed"

_DIM_NAMES_BY_RANK: dict[int, tuple[str, ...]] = {
    1: ("x",),
    2: ("y", "x"),
    3: ("layer", "y", "x"),
}


def _xarray() -> Any:
    """Import xarray, or say which extra installs it."""
    try:
        import xarray
    except ImportError as exc:
        raise ImportError(
            "sesmax_core.io requires xarray and zarr, which are optional "
            "dependencies. Install them with `pip install sesmax-core[xarray]` "
            "(or `uv sync --extra xarray`)."
        ) from exc
    return xarray


def _infer_dims(shapes: dict[str, tuple[int, ...]]) -> dict[str, tuple[str, ...]]:
    """The dims of each field, without the time: by rank, or its own on a clash.

    Args:
        shapes: ``field -> shape``, excluding time, if any.

    Returns:
        The canonical names of the field's rank (``("dim0", "dim1", ...)`` for
        unknown ranks), or ``<field>_<dim>`` where another field has one of these
        names at another size (the slow and fast variables of a two-level model).
    """
    by_rank = {
        name: _DIM_NAMES_BY_RANK.get(
            len(shape), tuple(f"dim{i}" for i in range(len(shape)))
        )
        for name, shape in shapes.items()
    }
    sizes: dict[str, set[int]] = {}
    for name, dims in by_rank.items():
        for dim, size in zip(dims, shapes[name], strict=True):
            sizes.setdefault(dim, set()).add(size)
    return {
        name: tuple(f"{name}_{dim}" for dim in dims)
        if any(len(sizes[dim]) > 1 for dim in dims)
        else dims
        for name, dims in by_rank.items()
    }


def _state_attrs(state_class: type) -> dict[str, str]:
    """Build the standard ``state_class`` / ``state_module`` attrs."""
    return {
        "state_class": state_class.__name__,
        "state_module": state_class.__module__,
    }


def state_to_dataset(
    state: State,
    *,
    time: float | None = None,
    attrs: dict[str, Any] | None = None,
) -> xr.Dataset:
    """Convert a single model State to an xarray Dataset.

    Each field of the State PyTree becomes a Dataset variable. Dimension
    names are inferred from array rank using the canonical convention
    (1D → ``x``; 2D → ``y x``; 3D → ``layer y x``), and are the field's own
    (``y_x``) where two fields give one name different sizes.

    Args:
        state: A sesmax ``State`` instance (equinox.Module subclass).
        time: Optional scalar time at which this state was sampled. If
            provided, a singleton ``time`` dimension is prepended to every
            variable and a matching coordinate is created.
        attrs: Extra attrs to merge into the Dataset (in addition to the
            automatic ``state_class`` / ``state_module`` markers).

    Returns:
        Self-describing xarray Dataset suitable for round-tripping via
        :func:`dataset_to_state`.
    """
    xr = _xarray()

    fields = {f.name: getattr(state, f.name) for f in dataclasses.fields(state)}
    leaves = {name: np.asarray(values(value)) for name, value in fields.items()}
    data_vars: dict[str, tuple[tuple[str, ...], np.ndarray, dict[str, str]]] = {}
    for name, dims in _infer_dims({n: x.shape for n, x in leaves.items()}).items():
        leaf = leaves[name]
        if time is not None:
            dims, leaf = ("time", *dims), leaf[None]
        data_vars[name] = (dims, leaf, _field_attrs(fields[name]))

    coords: dict[str, tuple[tuple[str, ...], np.ndarray]] = {}
    if time is not None:
        coords["time"] = (("time",), np.asarray([time], dtype=np.float64))

    ds = xr.Dataset(data_vars, coords=coords)
    ds.attrs.update(_state_attrs(type(state)))
    if attrs:
        ds.attrs.update(attrs)
    return ds


def apply_layout(ds: xr.Dataset, layout: Layout, *, ghosts: bool = True) -> xr.Dataset:
    """A dataset of states with the dimensions, coordinates and units of a layout.

    Args:
        ds: What :func:`state_to_dataset` or :func:`snapshots_to_dataset` gave.
        layout: The layout of the state.
        ghosts: Keep the ghosts, as a restart that has to be exact needs. Without
            them :func:`dataset_to_state` still gives arrays of the model's shape, with
            zeros there for the model's boundary conditions to fill.

    Returns:
        A new dataset, with the version of the layout in ``sesmax_io_version``.

    Examples:
        >>> import jax.numpy as jnp
        >>> import numpy as np
        >>> from sesmax_core.component import Labelled, Layout
        >>> from sesmax_core.io import apply_layout, state_to_dataset
        >>> from sesmax_testing import L96State
        >>> layout = Layout(
        ...     fields={"x": Labelled(("site",), {"units": "1"})},
        ...     coords={"site": Labelled(("site",), {}, np.arange(4))},
        ...     ghosts={"site": (1, 0)},
        ... )
        >>> ds = state_to_dataset(L96State(x=jnp.arange(4.0)))
        >>> apply_layout(ds, layout, ghosts=False)["x"].values.tolist()
        [1.0, 2.0, 3.0]
    """
    xr = _xarray()

    def inside(labelled: Labelled) -> dict[str, slice]:
        """The points of an array that are kept."""
        if ghosts:
            return {}
        cut = {dim: layout.ghosts[dim] for dim in labelled.dims if dim in layout.ghosts}
        return {dim: slice(low, -high or None) for dim, (low, high) in cut.items()}

    data = {}
    for name, labelled in layout.fields.items():
        dims = tuple(dim for dim in ds[name].dims if dim == "time") + labelled.dims
        attrs = {**ds[name].attrs, **labelled.attrs}
        kept = inside(labelled)
        if kept:
            pairs = (layout.ghosts.get(dim, (0, 0)) for dim in labelled.dims)
            attrs[_REMOVED] = [int(count) for pair in pairs for count in pair]
        data[name] = xr.Variable(dims, ds[name].values, attrs).isel(kept)
    coords = {
        name: xr.Variable(labelled.dims, labelled.values, dict(labelled.attrs)).isel(
            inside(labelled)
        )
        for name, labelled in layout.coords.items()
    }
    if "time" in ds.coords:
        time = {"units": layout.time_units, "long_name": "time since the start"}
        coords["time"] = xr.Variable(("time",), ds["time"].values, time)
    out = xr.Dataset(data, coords=coords, attrs=ds.attrs)
    return out.assign_attrs({LAYOUT_ATTR: LAYOUT_VERSION, "Conventions": "CF-1.10"})


def match_layout(ds: xr.Dataset, like: xr.Dataset) -> xr.Dataset:
    """Snapshots stored before there were layouts, with the layout of later ones.

    Args:
        ds: The snapshots, of the same model on the same grid as ``like``.
        like: Snapshots that :func:`apply_layout` has written.

    Returns:
        ``ds`` on the dimensions and the coordinates of ``like``, without the ghosts
        that it is without; ``ds`` itself if the two have the same version.
    """
    if ds.attrs.get(LAYOUT_ATTR) == like.attrs.get(LAYOUT_ATTR):
        return ds
    xr = _xarray()
    data = {}
    for name, variable in like.data_vars.items():
        old = ds[name].variable
        pairs = _pairs(variable.attrs.get(_REMOVED), old.ndim - 1)
        cut = [slice(None), *(slice(low, -high or None) for low, high in pairs)]
        data[name] = xr.Variable(variable.dims, old[tuple(cut)].data, variable.attrs)
    fixed = {k: v for k, v in like.coords.items() if "time" not in v.dims}
    time = xr.Variable(("time",), ds["time"].values, like["time"].attrs)
    out = xr.Dataset(data, coords={**fixed, "time": time}, attrs=ds.attrs)
    return out.assign_attrs({k: like.attrs[k] for k in (LAYOUT_ATTR, "Conventions")})


def _pairs(removed: Any, rank: int) -> list[tuple[int, int]]:
    """The ghosts removed before and after each dim, from the attribute."""
    flat = [0] * (2 * rank) if removed is None else [int(n) for n in removed]
    return list(zip(flat[::2], flat[1::2], strict=True))


def _field_attrs(field: Any) -> dict[str, str]:
    """What rebuilds a `gridax.CField`: its dims and its point. None for an array.

    A snapshot stacked by ``vmap`` or ``diffrax`` has a first dim the state
    has not; only the grid dims and those before them are recorded.
    """
    if not is_field(field):
        return {}
    dims = [dim for dim in field.dims if not dim.startswith("batch")]
    return {"cfield_dims": " ".join(dims), "cfield_loc": str(field.loc)}


def _with_attrs(array: Array, attrs: Any) -> Any:
    """The array, or the `gridax.CField` that :func:`_field_attrs` recorded."""
    if "cfield_loc" not in attrs:
        return array
    dims = attrs["cfield_dims"].split()
    return CField(array, dims[len(dims) - array.ndim :], loc=attrs["cfield_loc"])


def snapshots_to_dataset(
    snapshots: State,
    ts: jnp.ndarray | np.ndarray,
    *,
    state_class: type[State] | None = None,
    attrs: dict[str, Any] | None = None,
) -> xr.Dataset:
    """Convert a time-stacked PyTree of states to an xarray Dataset.

    ``diffrax.diffeqsolve`` returns a ``Solution`` whose ``ys`` field has
    the same PyTree structure as ``y0`` but with each leaf array stacked
    along a leading time axis. This function maps that structure into an
    xarray Dataset with a proper ``time`` coordinate.

    Args:
        snapshots: PyTree (typically ``sol.ys``) where each leaf has shape
            ``(Nt, ...)``. Must be the same class as a single State.
        ts: 1-D array of save times of length ``Nt``.
        state_class: Optional explicit State class. If omitted, the class
            of ``snapshots`` is used (this is the common case for
            ``sol.ys`` since diffrax preserves the y0 type).
        attrs: Extra attrs to merge into the Dataset.

    Returns:
        Dataset with a ``time`` coordinate and one variable per State
        field, each carrying the canonical dimension names.
    """
    xr = _xarray()

    if state_class is None:
        state_class = type(snapshots)

    ts_np = np.asarray(ts)
    if ts_np.ndim != 1:
        raise ValueError(f"ts must be 1-D, got shape {ts_np.shape}")

    fields = {
        f.name: getattr(snapshots, f.name) for f in dataclasses.fields(state_class)
    }
    leaves = {name: np.asarray(values(value)) for name, value in fields.items()}
    for name, leaf in leaves.items():
        if leaf.shape[0] != ts_np.shape[0]:
            raise ValueError(
                f"snapshot leaf {name!r} has leading dim {leaf.shape[0]} "
                f"but ts has length {ts_np.shape[0]}"
            )
    data_vars: dict[str, tuple[tuple[str, ...], np.ndarray, dict[str, str]]] = {
        name: (("time", *dims), leaves[name], _field_attrs(fields[name]))
        for name, dims in _infer_dims(
            {n: x.shape[1:] for n, x in leaves.items()}
        ).items()
    }

    ds = xr.Dataset(data_vars, coords={"time": (("time",), ts_np)})
    ds.attrs.update(_state_attrs(state_class))
    if attrs:
        ds.attrs.update(attrs)
    return ds


def dataset_to_state(
    ds: xr.Dataset,
    state_class: type[State] | None = None,
    *,
    time_index: int = -1,
) -> State:
    """Reconstruct a single State from an xarray Dataset.

    The inverse of :func:`state_to_dataset` and :func:`snapshots_to_dataset`.
    If the Dataset has a ``time`` axis, ``time_index`` selects which slice
    to materialize (default: the last slice, suitable for restart from a
    final state).

    Args:
        ds: Dataset previously produced by ``state_to_dataset`` or
            ``snapshots_to_dataset``.
        state_class: Target State class. If omitted, recovered from the
            Dataset attrs (``state_class`` and ``state_module``).
        time_index: Time slice to extract when ``ds`` has a ``time``
            dimension. Defaults to ``-1``.

    Returns:
        State instance whose fields are JAX arrays matching the Dataset
        variables. The ghosts that a store is without (:func:`apply_layout`) are zero;
        the model's ``apply_boundary_conditions`` fills them.
    """
    if state_class is None:
        try:
            module_name = ds.attrs["state_module"]
            class_name = ds.attrs["state_class"]
        except KeyError as exc:
            raise ValueError(
                "dataset_to_state called without state_class and the Dataset "
                "is missing 'state_class'/'state_module' attrs"
            ) from exc
        # Auto-import is allowlisted to the sesmax packages (and to somax,
        # whose stores are read through the module translation below) so
        # that loading a zarr store with attacker-controlled attrs cannot
        # trigger arbitrary import side effects. If the persisted
        # ``state_module`` is anywhere else, the caller must pass
        # ``state_class`` explicitly.
        root = module_name.split(".")[0]
        if root == "somax":
            module_name = _translate_somax_module(module_name)
        elif not (root == "sesmax" or root.startswith("sesmax_")):
            raise ValueError(
                f"refusing to auto-import state_module {module_name!r}: only "
                f"the sesmax packages (and somax) are allowlisted for "
                f"auto-recovery. Pass state_class explicitly to load this "
                f"dataset."
            )
        module = importlib.import_module(module_name)
        state_class = getattr(module, class_name)

    kwargs = {}
    for field in dataclasses.fields(state_class):
        if field.name not in ds.variables:
            raise ValueError(
                f"Dataset is missing variable {field.name!r} required by "
                f"{state_class.__name__}"
            )
        var = ds[field.name]
        if "time" in var.dims:
            var = var.isel(time=time_index)
        # zeros in place of the ghosts that `apply_layout` left out
        array = np.pad(var.values, _pairs(var.attrs.get(_REMOVED), var.ndim))
        kwargs[field.name] = _with_attrs(jnp.asarray(array), var.attrs)

    return state_class(**kwargs)


# Where somax's state modules (as somax 9cb19b3 records them in
# ``state_module``) live in sesmax, in the order the rewrite applies them.
_SOMAX_MODULE_RULES: tuple[tuple[str, str], ...] = (
    ("somax._src.models.lorenz", "sesmax_testing._src.toys.lorenz"),
    ("somax._src.models.pde", "sesmax_testing._src.toys.pde"),
    ("somax._src.models.swm.linear_1d", "sesmax_testing._src.toys.swm.linear_1d"),
    ("somax._src.models.swm.nonlinear_1d", "sesmax_testing._src.toys.swm.nonlinear_1d"),
    ("somax._src.models.swm.linear_2d", "sesmax_testing._src.toys.swm.linear_2d"),
    ("somax._src.core.", "sesmax_core._src."),
)


def _translate_somax_module(module_name: str) -> str:
    """The sesmax module that holds a state class somax recorded as ``module_name``.

    Lets a store written by somax load in sesmax without ``state_class``.
    Raises when the class has no sesmax home yet (an ocean model before the
    ocean component exists), naming the way out.
    """
    for old, new in _SOMAX_MODULE_RULES:
        if module_name.startswith(old):
            translated = new + module_name[len(old) :]
            try:
                found = importlib.util.find_spec(translated) is not None
            except ModuleNotFoundError:  # a parent package is not there yet
                found = False
            if found:
                return translated
            break
    raise ValueError(
        f"state_module {module_name!r} was written by somax and has no "
        f"sesmax module yet. Pass state_class explicitly to load this dataset."
    )


def save_dataset(ds: xr.Dataset, path: str | Path, *, mode: str = "w") -> None:
    """Persist a Dataset to a zarr store.

    Uses zarr v3 by default. The store is a directory tree at ``path``.

    Args:
        ds: Dataset to write.
        path: Filesystem path for the zarr store (directory).
        mode: ``"w"`` to overwrite, ``"w-"`` to fail if exists,
            ``"a"`` to append.
    """
    path = Path(path)
    # consolidated=False because consolidated metadata is not part of the
    # zarr v3 spec; xarray emits a ZarrUserWarning otherwise.
    ds.to_zarr(path, mode=mode, zarr_format=3, consolidated=False)


def load_dataset(path: str | Path) -> xr.Dataset:
    """Open a zarr store as an xarray Dataset.

    Returns a Dataset backed by the on-disk store. Variables are read
    lazily by xarray on first access (no extra chunking framework
    required). Pass the result through ``.load()`` to materialize, or
    use dask-aware tooling if you need parallel chunking.

    Args:
        path: Filesystem path to a zarr store written by
            :func:`save_dataset`.
    """
    xr = _xarray()

    return xr.open_zarr(Path(path), consolidated=False)


def append_to_dataset(
    ds: xr.Dataset,
    path: str | Path,
    *,
    append_dim: str = "time",
) -> None:
    """Append a Dataset to an existing zarr store along a dimension.

    Used by chunked-integration workflows (see GitHub issue #70) where
    snapshots are written incrementally rather than all at once.

    Args:
        ds: Dataset to append. Must share dim ordering and non-append
            shapes with the existing store.
        path: Existing zarr store written by :func:`save_dataset`.
        append_dim: Dimension to append along. Defaults to ``"time"``. A variable
            without it, such as the coordinates of the grid, is in the store already
            and is not written again.
    """
    ds = ds.drop_vars([v for v in ds.variables if append_dim not in ds[v].dims])
    ds.to_zarr(Path(path), mode="a", append_dim=append_dim, consolidated=False)


# ----------------------------------------------------------------------
# Scale metadata
# ----------------------------------------------------------------------

#: Prefix for the non-dimensionalisation attrs written onto a Dataset.
# The attr prefixes keep somax's spelling: they are part of the on-disk
# format, so stores written by somax and by sesmax read the same.
SCALES_ATTR_PREFIX = "somax:scales:"


def scales_attrs(scales: Any) -> dict[str, Any]:
    """Flat Dataset attrs describing the scale set a run used.

    netCDF and Zarr attrs must be scalars or strings, so the ``Scales``
    fields are written one per key under
    :data:`SCALES_ATTR_PREFIX` rather than as a nested mapping. The
    derived time scale is included because re-dimensionalising a time
    axis offline needs it and it cannot be recomputed from ``L`` and
    ``U`` alone — the scale families disagree about it.

    Args:
        scales: A :class:`~sesmax_core.Scales`.

    Returns:
        Attrs to merge into a Dataset, e.g.
        ``{"somax:scales:kind": "advective", "somax:scales:L": 1e6, ...}``.
    """
    return {
        f"{SCALES_ATTR_PREFIX}kind": scales.kind,
        f"{SCALES_ATTR_PREFIX}L": float(scales.L),
        f"{SCALES_ATTR_PREFIX}U": float(scales.U),
        f"{SCALES_ATTR_PREFIX}H": float(scales.H),
        f"{SCALES_ATTR_PREFIX}f0": float(scales.f0),
        f"{SCALES_ATTR_PREFIX}T": float(scales.T),
        f"{SCALES_ATTR_PREFIX}g": float(scales.g),
    }


def transform_attrs(transform: Any) -> dict[str, dict[str, Any]]:
    """Per-variable ``loc`` / ``scale`` attrs for an affine transform.

    Only scalar leaves are written: a per-gridpoint ``loc`` or ``scale``
    is an array the size of the field itself and belongs in the data,
    not in the metadata. Such a variable simply gets no attrs, and
    offline re-dimensionalisation needs the transform itself.

    Args:
        transform: A :class:`~sesmax_core.StateAffine`.

    Returns:
        Mapping from variable name to the attrs for that variable.
    """
    out: dict[str, dict[str, Any]] = {}
    # ``dataclasses.fields`` excludes the ``ClassVar`` metadata a state
    # may declare (``scale_kinds``); that is a dict
    # describing the state, not leaves of it.
    fields = (
        dataclasses.fields(type(transform.loc))
        if dataclasses.is_dataclass(type(transform.loc))
        else ()
    )
    for name in (f.name for f in fields):
        loc = getattr(transform.loc, name)
        scale = getattr(transform.scale, name)
        if jnp.ndim(loc) == 0 and jnp.ndim(scale) == 0:
            out[name] = {"loc": float(loc), "scale": float(scale)}
    return out


def apply_scale_metadata(
    ds: xr.Dataset,
    *,
    scales: Any | None = None,
    transform: Any | None = None,
    nondimensional: bool = False,
) -> xr.Dataset:
    """Attach scale / transform metadata to an exported Dataset.

    Enough for a downstream tool to re-dimensionalise offline, which is
    where re-dimensionalisation happens: sesmax itself reports
    diagnostics in whatever units its model runs in.

    Args:
        ds: The Dataset to annotate, modified in place and returned.
        scales: Optional :class:`~sesmax_core.Scales` for the run.
        transform: Optional :class:`~sesmax_core.StateAffine` whose scalar
            ``loc`` / ``scale`` leaves become per-variable attrs.
        nondimensional: Mark every variable's ``units`` as ``"-"``.

    Returns:
        The same Dataset.
    """
    if scales is not None:
        ds.attrs.update(scales_attrs(scales))
    if transform is not None:
        for name, attrs in transform_attrs(transform).items():
            if name in ds:
                ds[name].attrs.update(attrs)
    if nondimensional:
        for name in ds.data_vars:
            ds[name].attrs["units"] = "-"
    return ds
