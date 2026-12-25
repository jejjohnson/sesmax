# Ocean: basin data

Needs the `[data]` extra (`pip install sesmax-ocean[data]`). A bundle is the mask, the depth and the forcing of a basin on one grid, as a Zarr store. geotoolz makes a real one from GEBCO and ERA5 with `xrops.ocn.build_basin_bundle`, which owns the layout; `read_bundle` reads it and checks what the scenarios need of it. The scenarios `gulf_stream`, `med_sea`, `north_atlantic` and `southern_ocean` run on it (see [scenarios](ocean_scenarios.md)).

The four basins of `sesmax-ocean data build` are real. `packages/sesmax-ocean/scripts/real_basin.py` takes the coast and the depths from ETOPO1 and the wind from the monthly QuikSCAT stress of November 1999 to October 2009, both from NOAA CoastWatch's ERDDAP server, which needs no account, and `build_basin_bundle` puts them on the grid. The wind is a mean over the year, so it has no seasons. Cells with sea ice in some winters take the wind of the nearest cell without, because the months beside the ice are spoilt. South of about 60°S that is most of the Southern Ocean, so its wind there is that of the ice edge, in stripes along the meridians, and has no polar easterlies. The heat flux is zero. The script needs `uv`, which gives it an environment of its own.

`gulf_stream`, `med_sea` and `north_atlantic` are on a plane, and `southern_ocean` is a band of the sphere that goes all the way round, with every third point of ETOPO1. `placeholder_bundle` makes a stand-in with the same layout. Its shapes are made up, as in somax, and a scenario warns when it reads one. A placeholder on a plane is on a Mercator map, as a real bundle is, where somax had cells uniform in degrees and rounded lengths.

The command `sesmax-ocean data` builds and fetches the bundles with DVC. `init` takes the URL of a DVC remote and writes it for the checkout alone; in somax it asked for a backend as well and changed the configuration that git tracks. Without a URL it uses `<AZURE_STORAGE_FOLDER>/sesmax/dvc` in the container `AZURE_STORAGE_CONTAINER`. `write` makes one placeholder without DVC.

::: sesmax_ocean.basins
