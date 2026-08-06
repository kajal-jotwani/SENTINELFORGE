"""Architectural boundaries enforced by walking the AST rather than by convention.

A rule that only lives in a document is a rule that gets broken during a deadline.
"""

import ast
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_MODULE = REPO_ROOT / "packages" / "core" / "config.py"

ENV_ACCESSORS = {"getenv", "environ", "environb", "putenv"}


def _python_sources(*roots: str) -> list[Path]:
    files: list[Path] = []
    for root in roots:
        files.extend(sorted((REPO_ROOT / root).rglob("*.py")))
    return files


def _reads_environment(tree: ast.AST) -> list[str]:
    """Find os.environ / os.getenv style access, including `from os import getenv`."""
    offences: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in ENV_ACCESSORS:
            value = node.value
            if isinstance(value, ast.Name) and value.id == "os":
                offences.append(f"os.{node.attr} at line {node.lineno}")
        elif isinstance(node, ast.ImportFrom) and node.module == "os":
            for alias in node.names:
                if alias.name in ENV_ACCESSORS:
                    offences.append(f"from os import {alias.name} at line {node.lineno}")

    return offences


@pytest.mark.parametrize("path", _python_sources("packages", "services"), ids=lambda p: str(p.name))
def test_environment_is_read_only_in_config(path: Path) -> None:
    if path == CONFIG_MODULE:
        return
    tree = ast.parse(path.read_text(), filename=str(path))
    offences = _reads_environment(tree)
    assert not offences, (
        f"{path.relative_to(REPO_ROOT)} reads the environment directly: {offences}. "
        "Add the setting to packages/core/config.py instead."
    )


def test_the_boundary_check_actually_detects_a_violation() -> None:
    """Negative control: a check that cannot fail proves nothing."""
    assert _reads_environment(ast.parse("import os\nk = os.environ['SECRET']\n"))
    assert _reads_environment(ast.parse("from os import getenv\nk = getenv('SECRET')\n"))
    assert not _reads_environment(ast.parse("import os\np = os.path.join('a', 'b')\n"))
