"""Public surface for the priors of the ocean models.

:func:`ocean_priors` is what the ocean's component registers as its ``priors``:
the prior of a model's initial state, centred on a background, which an
experiment merges with the priors of the terms.
"""

from __future__ import annotations

from sesmax_ocean._src.priors import ocean_priors


__all__ = ["ocean_priors"]
