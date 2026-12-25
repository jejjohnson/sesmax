# I/O

Needs the `[xarray]` extra (`pip install sesmax-core[xarray]`). Round-trippable conversion between model states and self-describing xarray Datasets, and Zarr save and load. A Dataset records its state class, so `dataset_to_state` recovers it; stores written by somax load as the matching sesmax classes.

## What a store says

`apply_layout` writes the `Layout` that a component gives with a run (`BuiltRun.layout`) on a dataset of states: the names of the dimensions, the coordinates and the units. The run loop does so for `snapshots.zarr`, `final_state.zarr` and the checkpoints. For the models of the ocean:

| Run | Dimensions | Coordinates |
|---|---|---|
| shallow water on a plane | `thickness (y, x)`, `zonal_velocity (y, x_u)`, `meridional_velocity (y_v, x)` | `x`, `y`, `x_u`, `y_v` in metres from the south-west corner |
| quasi-geostrophic on a plane | `potential_vorticity (y, x)` | `x`, `y` in metres, of the corners of the cells, the walls included |
| a real basin on a plane | as above | `lon` and `lat` beside each of the metres |
| a band of the sphere | `lat`, `lon`, `lat_v`, `lon_u` | degrees |
| a mesh of triangles | `potential_vorticity (vertex)` | `x`, `y`, and `lon`, `lat` in a real basin, of the vertices; `triangles (triangle, corner)`, after the UGRID conventions |

A layered model has a dimension `layer` before these. Each field keeps the points the model has it on, and its attribute `stagger` names them: `t`, `u`, `v`, or `q` for the corners. No field is interpolated. `wet` is one on water, where the model has a mask. A dimensionless run has the unit `-`.

The snapshots are written without their ghost cells, and `dataset_to_state` puts zeros there, for `model.apply_boundary_conditions` to fill, as `run_chunks` does before the first step. The attribute `sesmax_io_version` is the version of the layout. A store without it was written before there was one: its dimensions are named by rank and it has its ghosts. It still loads and still starts a run, and `match_layout` puts it on the layout of a later one, as `open_run` does.

::: sesmax_core.io
