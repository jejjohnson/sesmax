# Ocean: meshes

Needs the `[mesh]` extra (`pip install sesmax-ocean[mesh]`). `basin_mesh` cuts the sea inside a coastline, around its islands, into triangles, for [`BarotropicMeshQG` and `BaroclinicMeshQG`](ocean_qg.md#on-a-mesh). `coastlines` draws the coast and the islands from a depth on a grid, without the straits and headlands that the edges are too long to follow. A run spec asks for one with `discretization.kind: mesh` ([scenarios](ocean_scenarios.md#a-mesh-of-triangles)).

::: sesmax_ocean.meshes
