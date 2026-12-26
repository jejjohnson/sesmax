"""Guards on the public API surface of ``sesmax_param``.

Every name is exported from the top level and from the public submodule that
owns it. A name that leaves ``__all__`` or stops importing fails here.
"""

from __future__ import annotations

import importlib
import pkgutil
from pathlib import Path

import pytest

import sesmax_param


SUBMODULES = [
    "basis",
    "covariance",
    "da",
    "error",
    "forcing",
    "multiscale",
    "parameterizations",
    "priors",
]

# Modules behind an optional dependency, kept out of the top-level namespace.
OPTIONAL = {"da"}


def test_version_is_a_dotted_string() -> None:
    major, minor, patch = sesmax_param.__version__.split(".")[:3]
    assert all(part.isdigit() for part in (major, minor, patch))


def test_all_is_sorted_and_unique() -> None:
    assert sesmax_param.__all__ == sorted(sesmax_param.__all__)
    assert len(sesmax_param.__all__) == len(set(sesmax_param.__all__))


@pytest.mark.parametrize("name", sesmax_param.__all__)
def test_every_exported_name_is_importable(name: str) -> None:
    assert hasattr(sesmax_param, name), f"{name} is in __all__ but not defined"


def test_submodules_are_exactly_the_public_modules() -> None:
    found = {
        info.name
        for info in pkgutil.iter_modules(sesmax_param.__path__)
        if not info.name.startswith("_")
    }
    assert found == set(SUBMODULES)


@pytest.mark.parametrize("name", SUBMODULES)
def test_submodule_all_is_sorted_and_exported(name: str) -> None:
    module = importlib.import_module(f"sesmax_param.{name}")
    assert module.__all__ == sorted(module.__all__)
    for exported in module.__all__:
        if name in OPTIONAL:
            assert not hasattr(sesmax_param, exported)
        else:
            assert getattr(sesmax_param, exported) is getattr(module, exported)


def test_package_is_typed() -> None:
    """PEP 561 marker must ship so downstream type checkers see annotations."""
    marker = Path(sesmax_param.__path__[0]) / "py.typed"
    assert marker.is_file(), f"missing PEP 561 marker at {marker}"
