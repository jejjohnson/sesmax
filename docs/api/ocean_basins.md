# Ocean: basin data

Needs the `[data]` extra (`pip install sesmax-ocean[data]`). A bundle is the mask, the depth and the forcing of a basin on one grid, as a Zarr store. geotoolz makes a real one from GEBCO and ERA5 with `xrops.ocn.build_basin_bundle`, which owns the layout; `read_bundle` reads it and checks what the scenarios need of it. The scenarios `gulf_stream`, `med_sea`, `north_atlantic` and `southern_ocean` run on it (see [scenarios](ocean_scenarios.md)).

`placeholder_bundle` makes a stand-in with the same layout. Its shapes are made up, as in somax, and a scenario warns when it reads one. A placeholder on a plane is on a Mercator map, as a real bundle is, where somax had cells uniform in degrees and rounded lengths.

The command `sesmax-ocean data` builds and fetches the bundles with DVC. `init` takes the URL of a DVC remote and writes it for the checkout alone; in somax it asked for a backend as well and changed the configuration that git tracks. Without a URL it uses `<AZURE_STORAGE_FOLDER>/sesmax/dvc` in the container `AZURE_STORAGE_CONTAINER`. `write` makes one bundle without DVC.

::: sesmax_ocean.basins
