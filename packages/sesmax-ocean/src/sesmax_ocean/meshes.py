"""Public surface for the triangle meshes the ocean models run on.

:func:`basin_mesh` makes the mesh of a basin from its coastline and islands, for
:class:`sesmax_ocean.qg.BarotropicMeshQG` and :class:`sesmax_ocean.qg.BaroclinicMeshQG`,
and :func:`coastlines` draws those lines from a depth. Both need the ``mesh`` extra.
"""

from __future__ import annotations

from sesmax_ocean._src.meshes import basin_mesh, coastlines


__all__ = ["basin_mesh", "coastlines"]
