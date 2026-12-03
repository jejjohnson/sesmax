"""The console script, which says what to install when the extra is missing."""

from __future__ import annotations

import sys


def main() -> None:
    """Entry point of ``sesmax-ocean``.

    Examples:
        From a shell, with the ``data`` extra installed::

            $ sesmax-ocean data status
    """
    try:
        from sesmax_ocean._src.basins.commands import main as run
    except ImportError as exc:
        sys.exit(f"{exc}\nsesmax-ocean needs: pip install 'sesmax-ocean[data]'")
    run()
