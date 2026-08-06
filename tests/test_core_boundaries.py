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


def _os_bindings(tree: ast.AST) -> set[str]:
    """Every name `os` is reachable under, so `import os as _os` cannot slip past."""
    bindings = {"os"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "os":
                    bindings.add(alias.asname or "os")
    return bindings


def _reads_environment(tree: ast.AST) -> list[str]:
    """Find os.environ / os.getenv access, including aliased and from-imports.

    This catches accidental use, not a determined bypass: getattr(os, "environ") and
    importlib still get through. The guarantee it provides is that adding an env read
    during a deadline is noisy rather than silent.
    """
    offences: list[str] = []
    bindings = _os_bindings(tree)

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in ENV_ACCESSORS:
            value = node.value
            if isinstance(value, ast.Name) and value.id in bindings:
                offences.append(f"{value.id}.{node.attr} at line {node.lineno}")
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


@pytest.mark.parametrize(
    "source",
    [
        "import os\nk = os.environ['SECRET']\n",
        "import os as _os\nk = _os.environ['SECRET']\n",
        "import os as _os\nk = _os.getenv('SECRET')\n",
        "from os import getenv\nk = getenv('SECRET')\n",
        "from os import environ as e\nk = e['SECRET']\n",
    ],
)
def test_the_boundary_check_detects_violations(source: str) -> None:
    """Negative control: a check that cannot fail proves nothing."""
    assert _reads_environment(ast.parse(source))


@pytest.mark.parametrize(
    "source",
    [
        "import os\np = os.path.join('a', 'b')\n",
        "class C:\n    environ = 1\nk = C.environ\n",
    ],
)
def test_the_boundary_check_does_not_false_positive(source: str) -> None:
    assert not _reads_environment(ast.parse(source))
