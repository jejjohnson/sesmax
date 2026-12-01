"""Public surface for what the ocean models show.

:func:`ocean_observables` is what the ocean's component registers as its
``observables``: the sea-surface height and the surface velocity of a model,
each a located field with the model's grid and mask, which an experiment reads
along a track.
"""

from __future__ import annotations

from sesmax_ocean._src.observables import ocean_observables


__all__ = ["ocean_observables"]
