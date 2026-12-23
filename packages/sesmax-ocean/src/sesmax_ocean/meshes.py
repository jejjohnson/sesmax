"""Public surface for the triangle meshes the ocean models run on.

:func:`basin_mesh` makes the mesh of a basin from its coastline, for
:class:`sesmax_ocean.qg.BarotropicMeshQG`. It needs the ``mesh`` extra.
"""

from __future__ import annotations

from sesmax_ocean._src.meshes import basin_mesh


__all__ = ["basin_mesh"]
