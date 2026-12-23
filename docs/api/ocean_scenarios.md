# Ocean: scenarios

A run spec has a scenario, a model and a discretization; `build_ocean_run` builds the run of the three, and the package registers it as a component, so `sesmax-experiment` finds the models by name. `SCENARIOS` and `MODELS` hold the entries. Of the six scenarios of somax only `global_ocean` cannot be built.

## The three parts of a run

| Block | Says | Holds |
|---|---|---|
| `scenario` | what is simulated | the extent or the basin, the constants, the wind, the initial condition |
| `model` | the equations | the name of the model, its layers, its parameters |
| `discretization` | how the domain is cut up | `kind`, and for a `grid` its cells `nx` and `ny` and the `scheme` of the face values |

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

`grid` is the only kind today, and it is the default. `barotropic_qg` and `multilayer_qg` advect with Arakawa's Jacobian, so they take no `scheme`. `ModelEntry.discretizations` says what each model takes, and `check_compatible` refuses a kind that a model does not run on.

A spec without the block still runs, with `nx` and `ny` in `scenario.grid` and the scheme in `model.params.method`. It builds the same run and keeps its configuration hash; the same spec written with the block has another hash. A setting given in both places is an error.

## Real basins

`gulf_stream`, `med_sea`, `north_atlantic` and `southern_ocean` read a [basin bundle](ocean_basins.md), named in `scenario.grid.bundle` (`data/basin/<name>.zarr` unless given), and start at rest.

| From the bundle | What the scenario does with it |
|---|---|
| the grid and the coast | they are the model's, so the run gives no `nx` or `ny` |
| `tau_x`, `tau_y` (Pa) | divided by ρ₀ and the depth of the layer they drive, which over a seabed is the local depth for a model of one layer; a quasi-geostrophic model takes their curl, which is zero next to land |
| `f0`, `beta` | the bundle has f₀ at its reference latitude and the models in the middle of the domain, so it is moved there: f₀ + β (L_y / 2 − y_ref) |
| `bathymetry` | the `seabed` of the shallow-water models, b = H − depth. A layered one refuses a basin with water no deeper than its upper layers together, because a layer cannot run dry. The quasi-geostrophic models have a flat bottom and refuse it. `scenario.grid.bottom: flat` runs any model without it, with its mean depth for the models of one layer |
| `heat` | left out, because no model has a temperature |

The shallow-water models (`nonlinear_swm`, `multilayer_nonlinear_swm`, `spherical_swm`) stop at the coast. The quasi-geostrophic ones do not hold the streamfunction constant along it, and warn of that on a real basin. On a plane they, and `reparam_multilayer_qg`, invert the vorticity on the whole rectangle, so their flow crosses land. On the sphere `spherical_qg` makes vorticity beside the coast.

## Run configs

The eight run configs of somax, and one of sesmax's own, are in `packages/sesmax-ocean/configs/`. The initial state of each, and its state after 20 steps, are held to stored reference arrays at a relative 1e-12 in float64 (`packages/sesmax-ocean/tests/scenarios/test_reference.py`).

Some things differ from somax:

- A key of a block that is not known is an error. somax refused one in `scenario.forcing` only, so a misspelt `lateral_viscosity` ran without viscosity.
- A dimensionless run takes no `model.params` and no `model.stratification`, because its numbers determine the model. somax refused some of them and dropped the rest.
- A model refuses a mask, a depth or a field of forcing that its builder does not read. somax dropped them.
- A dimensionless run on the sphere has the ghosts of its mask, and is dry on land.
- The linear shallow-water model is a test problem of the core, so the testing component offers `linear_swm`.

::: sesmax_ocean.scenarios
