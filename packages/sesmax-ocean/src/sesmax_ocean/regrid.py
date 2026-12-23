"""Public surface for moving an ocean state to a finer grid.

:func:`regrid_state` is what the ocean's component registers as its ``regrid``: it
reads the state of a coarse run on the grid of a finer one, so a cheap spin-up starts
an expensive run.
"""

from __future__ import annotations

from sesmax_ocean._src.regrid import regrid_state


__all__ = ["regrid_state"]
