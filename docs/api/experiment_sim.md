# Runs described by a spec

Needs the `[sim]` extra (`pip install sesmax-experiment[sim]`). A `RunSpec`, usually a YAML file, says which scenario and model to run, on which discretization, and for how long. The `discretization` block (`kind: grid`, `nx`, `ny`, or `kind: mesh` for a [model that runs on one](ocean_scenarios.md#a-mesh-of-triangles)) is optional: without it the component reads the cells from `scenario.grid`. `simulate`, `spinup` and `restart` find the component that offers the model, run it in chunks and write the artifacts, and the command `sesmax-experiment` does the same from a shell. A run can write checkpoints, and one that a monitor stops resumably is continued by `restart`. The restart writes in a new directory and names the run it continues as `parent` in its `manifest.json`, beside the `options` given with the spec, and `open_run` follows those links to read the snapshots of a run of several jobs as one dataset.

A saved state can start other runs than its own. With the same grid, `restart` takes it as it is, and the wind or the viscosity of the new spec may differ. With another grid, `restart(..., regrid=True)`, or `--regrid` in the shell, moves it to the grid of the new spec, so a cheap spin-up on a coarse grid starts a run on a fine one. The component does the move (`Component.regrid`); the ocean's is [`regrid_state`](ocean_regrid.md). The run is then a new one over the whole window of its spec, and its manifest marks the parent `regridded`.

The `output` block of a spec says what is written. `snapshots.zarr` holds the whole state every `save_interval`, with the [coordinates, the units and no ghost cells](io.md#what-a-store-says) where the component gives a layout, as the ocean does; `final_state.zarr` and the checkpoints have the same coordinates and keep the ghosts, so that a restart is exact. `output.fields` and `output.observables` name the fields of the state and the observables of the model's component (`Component.observables`) to write to `output.zarr` on their own cadence, `output.every` seconds of model time (the snapshots' by default), so a twin experiment can keep the surface height daily and the full state monthly. `output.means` writes the means over each interval between snapshots to `means.zarr`.

`draw_run`, or `sesmax-experiment draw <run>`, draws a stored run on a grid: a light PNG and a light HTML page with a time slider for each field, written beside the snapshots. It needs the `[figures]` extra as well.

::: sesmax_experiment.sim
    options:
      filters: ["!^app$", "!^main$"]
