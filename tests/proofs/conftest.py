"""Every item in this folder is in the proof tier."""

from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path

import pytest


HERE = Path(__file__).parent

# Without the group `proof` there is no noether, and the claims are left out.
collect_ignore_glob = [] if find_spec("noether") else ["*.py"]


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Mark the claims, which noether collects itself, and any plain test."""
    for item in items:
        if HERE in item.path.parents:
            item.add_marker(pytest.mark.proof)
