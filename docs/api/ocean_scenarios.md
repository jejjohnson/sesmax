# Ocean: scenarios

A run spec has a scenario, a model and a discretization; `build_ocean_run` builds the run of the three, and the package registers it as a component, so `sesmax-experiment` finds the models by name. `SCENARIOS` and `MODELS` hold the entries. Of the six scenarios of somax only `global_ocean` cannot be built.

## The three parts of a run

| Block | Says | Holds |
|---|---|---|
| `scenario` | what is simulated | the extent or the basin, the constants, the wind, the initial condition |
| `model` | the equations | the name of the model, its layers, its parameters |
| `discretization` | how the domain is cut up | `kind`; for a `grid` its cells `nx` and `ny` and the `scheme` of the face values; for a `mesh` the lengths of its edges |

```yaml
scenario:
  name: double_gyre
  grid: {Lx: 4.0e6, Ly: 4.0e6}
model:
  name: nonlinear_swm
  params: {bc: wall}
discretization: {kind: grid, nx: 64, ny: 64, scheme: weno5}
debug:
  discretization: {nx: 32, ny: 32}
```

`grid` is the default kind, and every model runs on one. `barotropic_qg` advects with Arakawa's Jacobian, so it takes no `scheme`; `multilayer_qg` advects with `wenoz9` unless given another, or `arakawa` for the Jacobian. `ModelEntry.discretizations` says what each model takes, and `check_compatible` refuses a kind that a model does not run on.

A spec without the block still runs, with `nx` and `ny` in `scenario.grid` and the scheme in `model.params.method`. It builds the same run and keeps its configuration hash; the same spec written with the block has another hash. A setting given in both places is an error.

## A mesh of triangles

`barotropic_qg` and `multilayer_qg` also run on a mesh, where they are [`BarotropicMeshQG` and `BaroclinicMeshQG`](ocean_qg.md#on-a-mesh). The other models refuse one. It needs the `mesh` extra.

```yaml
scenario:
  name: double_gyre
  grid: {Lx: 1.0e6, Ly: 1.0e6, coastline: ellipse}
model:
  name: barotropic_qg
  params: {lateral_viscosity: 500.0}
discretization: {kind: mesh, coast: 2.0e4, offshore: 4.0e4, band: 2.0e5}
```

| Setting | Says |
|---|---|
| `scenario.grid.coastline` | the shape of the basin as a line, with no cells: `box` (the default) or `ellipse`, which fill `Lx` by `Ly`, or a list of corners `[x, y]` in metres |
| `discretization.coast` | the length of a triangle's edge near the coast (m) |
| `discretization.offshore` | the length away from it, `coast` times 2, 4, …; the same as `coast` unless given |
| `discretization.band` | how far from the coast the finer edges reach (m), needed with `offshore` |

A run on a mesh starts at rest and has no dimensionless form or `scheme`. The coast of a real basin is the line where the depth of its bundle crosses `scenario.grid.coast_depth`, islands included. Straits and headlands narrower than one and a half edges are left out, and so are the smallest islands. The curl of the wind is read at the vertices. A snapshot has one value per vertex, and [its positions and the triangles](io.md#what-a-store-says) beside it.

## Real basins

`gulf_stream`, `med_sea`, `north_atlantic` and `southern_ocean` read a [basin bundle](ocean_basins.md), named in `scenario.grid.bundle` (`data/basin/<name>.zarr` unless given), and start at rest.

| From the bundle | What the scenario does with it |
|---|---|
| the grid and the coast | they are the model's, so the run gives no `nx` or `ny` |
| `tau_x`, `tau_y` (Pa) | divided by ρ₀ and the depth of the layer they drive, which over a seabed is the local depth for a model of one layer; a quasi-geostrophic model takes their curl, which is zero next to land |
| `f0`, `beta` | the bundle has f₀ at its reference latitude and the models in the middle of the domain, so it is moved there: f₀ + β (L_y / 2 − y_ref) |
| `bathymetry` | the `seabed` of the shallow-water models, b = H − depth. In a layered one the layers that have no room over a shelf thin out to a metre or two (`ThinLayers`), and the wind pushes the upper 20 m, whichever layers fill them. The quasi-geostrophic models have a flat bottom and refuse it, but `multilayer_qg` on a grid takes it with `model.params.seabed_smoothing` (m), [smoothed](ocean_qg.md#friction-along-the-coast-and-a-sea-floor). `scenario.grid.bottom: flat` runs any model without it, with its mean depth for the models of one layer |
| `heat` | left out, because no model of a scenario has a temperature |

`scenario.grid.coast_depth` (m) moves the coast out to an isobath, for a model with no shelves: shallower water becomes land, only the largest body of water stays, and banks of fewer than four cells are left out.

The shallow-water models (`nonlinear_swm`, `multilayer_nonlinear_swm`, `spherical_swm`) and the quasi-geostrophic models on a plane stop at the coast, on a grid and on a mesh. On the sphere `spherical_qg` does not hold the streamfunction constant along it: it makes vorticity beside the coast, and warns of that on a real basin.

## Run configs

The eight run configs of somax, and some of sesmax's own, are in `packages/sesmax-ocean/configs/`. The initial state of each, and its state after 20 steps, are held to stored reference arrays at a relative 1e-12 in float64 (`packages/sesmax-ocean/tests/scenarios/test_reference.py`). `doublegyre_bt_qg_mesh` is a small run on a mesh, 90 days on some 2 200 vertices, held to the model on a grid instead (`packages/sesmax-ocean/tests/qg/test_mesh.py`). The configs of the real basins have no reference arrays: a slow test takes the first steps of each on a placeholder. Run `southern_ocean_swm` in double precision (`JAX_ENABLE_X64=1`): in single precision the rounding of the thickness leaves speckle in the sea level.

Some things differ from somax:

- A key of a block that is not known is an error. somax refused one in `scenario.forcing` only, so a misspelt `lateral_viscosity` ran without viscosity.
- A dimensionless run takes no `model.params` and no `model.stratification`, because its numbers determine the model. somax refused some of them and dropped the rest.
- A model refuses a mask, a depth or a field of forcing that its builder does not read. somax dropped them.
- A dimensionless run on the sphere has the ghosts of its mask, and is dry on land.
- The linear shallow-water model is a test problem of the core, so the testing component offers `linear_swm`.

::: sesmax_ocean.scenarios
