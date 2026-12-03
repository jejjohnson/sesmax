"""The style that every restyled module of ``sesmax_ocean/_src`` keeps.

The rules are the checkable ones of the stack's Python style: einx in place of
``axis=``, ``.T``, ``reshape`` and ``None`` indexing; comments above a line, never
beside it; a docstring on every module, and a docstring with ``Examples:`` on every
public class and function; named dims on every jaxtyping array.

``AWAITING_RESTYLE`` lists the modules not restyled yet (epic #399). Each PR of the
epic removes the modules it restyles, so the list only shrinks, and a module that
leaves it is held to the rules from then on.
"""

from __future__ import annotations

import ast
import io
import re
import tokenize
from pathlib import Path

import pytest


#: An array type that is not the first argument of a jaxtyping dtype.
BARE_ARRAY = re.compile(r"(?<![\w.\[])(jax\.Array|jnp\.ndarray|Array)(?![\w,\]])")

SOURCE = Path(__file__).resolve().parents[1] / "src" / "sesmax_ocean" / "_src"

AWAITING_RESTYLE: frozenset[str] = frozenset(
    {
        "basins/bundle.py",
        "basins/commands.py",
        "basins/launch.py",
        "checks.py",
        "component.py",
        "eval.py",
        "resolution.py",
        "scenarios/blocks.py",
        "scenarios/cartesian.py",
        "scenarios/pairs.py",
        "scenarios/scenarios.py",
        "scenarios/sphere.py",
        "scenarios/types.py",
        "spherical/_geometry.py",
        "spherical/qg.py",
        "spherical/swm.py",
    }
)


def _modules() -> list[str]:
    """Every module of ``_src``, as a path relative to it."""
    paths = sorted(SOURCE.rglob("*.py"))
    return [path.relative_to(SOURCE).as_posix() for path in paths]


def _restyled() -> list[str]:
    """The modules held to the rules: every one not awaiting its restyle."""
    return [name for name in _modules() if name not in AWAITING_RESTYLE]


def _faults_in_code(tree: ast.Module) -> list[str]:
    """``axis=``, ``.T``, ``reshape`` and ``None`` indexing, with their lines."""
    faults = []
    # gridax's stencils move a field between points, so a call with ``src=`` or
    # ``dst=`` names its axis, even through a variable.
    # einx has no cumulative sum, so ``cumsum`` keeps its ``axis=``.
    staggered = {
        id(keyword)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and (
            {"src", "dst"} & {keyword.arg for keyword in node.keywords}
            or (isinstance(node.func, ast.Attribute) and node.func.attr == "cumsum")
        )
        for keyword in node.keywords
    }
    for node in ast.walk(tree):
        if id(node) in staggered:
            continue
        # gridax names its axes (``axis="y"``); a NumPy reduction numbers them.
        named = isinstance(node, ast.keyword) and isinstance(node.value, ast.Constant)
        if named and isinstance(node.value.value, str):
            continue
        if isinstance(node, ast.keyword) and node.arg == "axis":
            faults.append(f"line {node.value.lineno}: axis= (use einx)")
        if isinstance(node, ast.Attribute) and node.attr == "T":
            faults.append(f"line {node.lineno}: .T (use einx)")
        if isinstance(node, ast.Attribute) and node.attr == "reshape":
            faults.append(f"line {node.lineno}: reshape (use einx)")
        if isinstance(node, ast.Subscript):
            index = node.slice
            parts = index.elts if isinstance(index, ast.Tuple) else [index]
            if any(isinstance(p, ast.Constant) and p.value is None for p in parts):
                faults.append(f"line {node.lineno}: None indexing (use einx)")
    return faults


def _faults_in_comments(source: str) -> list[str]:
    """Comments that share their line with code."""
    faults = []
    lines_with_code = set()
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    skip = {
        tokenize.COMMENT,
        tokenize.NL,
        tokenize.NEWLINE,
        tokenize.INDENT,
        tokenize.DEDENT,
        tokenize.ENCODING,
        tokenize.ENDMARKER,
    }
    for token in tokens:
        if token.type == tokenize.COMMENT:
            if token.start[0] in lines_with_code:
                faults.append(f"line {token.start[0]}: comment beside code")
        elif token.type not in skip:
            lines_with_code.update(range(token.start[0], token.end[0] + 1))
    return faults


def _faults_in_docstrings(tree: ast.Module) -> list[str]:
    """A module without a docstring, or a public name without ``Examples:``."""
    faults = []
    if ast.get_docstring(tree) is None:
        faults.append("the module has no docstring")
    for node in tree.body:
        if not isinstance(node, ast.ClassDef | ast.FunctionDef):
            continue
        if node.name.startswith("_"):
            continue
        docstring = ast.get_docstring(node) or ""
        if "Examples:" not in docstring:
            faults.append(f"line {node.lineno}: {node.name} has no Examples:")
    return faults


def _faults_in_types(tree: ast.Module) -> list[str]:
    """``Array`` annotations without named dims (``Array``, ``jax.Array | CField``)."""
    faults = []
    for node in ast.walk(tree):
        annotations = []
        if isinstance(node, ast.arg | ast.AnnAssign) and node.annotation:
            annotations.append(node.annotation)
        if isinstance(node, ast.FunctionDef) and node.returns:
            annotations.append(node.returns)
        for annotation in annotations:
            text = ast.unparse(annotation)
            if BARE_ARRAY.search(text):
                faults.append(f"line {annotation.lineno}: {text} has no named dims")
    return faults


def test_the_allow_list_names_real_modules() -> None:
    missing = AWAITING_RESTYLE - set(_modules())
    assert not missing, f"no such module in _src: {sorted(missing)}"


@pytest.mark.parametrize("name", _restyled())
def test_a_restyled_module_keeps_the_style(name: str) -> None:
    source = (SOURCE / name).read_text()
    tree = ast.parse(source)
    faults = (
        _faults_in_code(tree)
        + _faults_in_comments(source)
        + _faults_in_docstrings(tree)
        + _faults_in_types(tree)
    )
    assert not faults, f"{name}:\n" + "\n".join(faults)


def test_each_rule_finds_its_fault() -> None:
    source = (
        "import jax.numpy as jnp\n"
        "def f(a: Array) -> Float[Array, 'y x']:\n"
        "    b = jnp.sum(a, axis=0)  # a sum\n"
        "    return a.T[:, None].reshape(-1)\n"
    )
    tree = ast.parse(source)
    found = (
        _faults_in_code(tree)
        + _faults_in_comments(source)
        + _faults_in_docstrings(tree)
        + _faults_in_types(tree)
    )
    expected = ["axis=", ".T", "reshape", "None indexing", "comment beside"]
    expected += ["no docstring", "no Examples:", "no named dims"]
    for fault in expected:
        assert any(fault in line for line in found), (fault, found)
    assert len(_faults_in_types(tree)) == 1


def test_a_named_axis_is_not_a_fault() -> None:
    tree = ast.parse('ops.difference(h, axis="y", src="T", dst="V")\n')
    assert _faults_in_code(tree) == []


def test_a_cumulative_sum_keeps_its_axis() -> None:
    source = "jnp.cumsum(a, axis=0)\njnp.sum(a, axis=0)\n"
    faults = _faults_in_code(ast.parse(source))
    assert faults == ["line 2: axis= (use einx)"]


def test_a_stencil_axis_in_a_variable_is_not_a_fault() -> None:
    source = "difference(u, grid, axis=along, src=at, dst=dst)\njnp.sum(u, axis=axis)\n"
    faults = _faults_in_code(ast.parse(source))
    assert faults == ["line 2: axis= (use einx)"]
