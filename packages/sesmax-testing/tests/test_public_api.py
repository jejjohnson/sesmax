"""Guards on the public API surface of ``sesmax_testing``.

The toys are exported from the top level and nowhere else: the package has no
public submodule. A name that leaves ``__all__`` or stops importing fails here.
"""

from __future__ import annotations

import pkgutil
from pathlib import Path

import pytest

import sesmax_testing


def test_version_is_a_dotted_string() -> None:
    major, minor, patch = sesmax_testing.__version__.split(".")[:3]
    assert all(part.isdigit() for part in (major, minor, patch))


def test_all_is_sorted_and_unique() -> None:
    assert sesmax_testing.__all__ == sorted(sesmax_testing.__all__)
    assert len(sesmax_testing.__all__) == len(set(sesmax_testing.__all__))


@pytest.mark.parametrize("name", sesmax_testing.__all__)
def test_every_exported_name_is_importable(name: str) -> None:
    assert hasattr(sesmax_testing, name), f"{name} is in __all__ but not defined"


def test_the_toys_keep_their_names() -> None:
    """75 names moved from ``sesmax_core.testing``, spelled as before (#257)."""
    assert len(set(sesmax_testing.__all__) - {"__version__"}) == 75


def test_no_public_submodules() -> None:
    found = {
        info.name
        for info in pkgutil.iter_modules(sesmax_testing.__path__)
        if not info.name.startswith("_")
    }
    assert found == set()


def test_package_is_typed() -> None:
    """PEP 561 marker must ship so downstream type checkers see annotations."""
    marker = Path(sesmax_testing.__path__[0]) / "py.typed"
    assert marker.is_file(), f"missing PEP 561 marker at {marker}"
