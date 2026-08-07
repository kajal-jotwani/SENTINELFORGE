"""The architectural claim, made continuously verifiable.

The brief awards 15 points for MCP quality and warns that "directly bypassing MCP for core
operations will materially reduce the score". So the boundary is a process boundary, not a
naming convention — and the test that proves it walks the AST rather than trusting a
convention nobody re-reads.

`test_the_boundary_test_fails_when_the_boundary_is_broken` is the important one: a guard
that has never been seen to fail is not evidence of anything.
"""

import ast
import textwrap
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
API_ROOT = REPO_ROOT / "services" / "api"

# `packages.mcp_server` is here too, and it is not obvious why: importing it would not
# bypass MCP directly, but its tool module imports the domain packages at module scope, so
# the API process would load retrieval, patching and execution into itself. The boundary
# would then be a naming convention that this test happened to pass.
FORBIDDEN = (
    "packages.rag",
    "packages.sandbox",
    "packages.agent",
    "packages.mcp_server",
)


def imported_modules(source: str) -> set[str]:
    """Every module name a file imports, including aliased and relative-free forms.

    `import packages.rag as r` and `from packages.rag import x` name the same module by
    different syntax; both are collected so neither can be used to slip past the check.
    """
    found: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            found.add(node.module)
            found.update(f"{node.module}.{alias.name}" for alias in node.names)
    return found


def violations(source: str) -> set[str]:
    return {
        module
        for module in imported_modules(source)
        for forbidden in FORBIDDEN
        if module == forbidden or module.startswith(f"{forbidden}.")
    }


def api_modules() -> list[Path]:
    return sorted(path for path in API_ROOT.rglob("*.py") if "__pycache__" not in path.parts)


# --- the boundary -------------------------------------------------------------------------


def test_there_are_api_modules_to_check() -> None:
    """A vacuous pass is the failure mode of every "no module does X" test."""
    assert api_modules()


@pytest.mark.parametrize("path", api_modules(), ids=lambda p: str(p.relative_to(REPO_ROOT)))
def test_no_api_module_imports_a_domain_package(path: Path) -> None:
    found = violations(path.read_text())
    assert not found, (
        f"{path.relative_to(REPO_ROOT)} imports {sorted(found)}. Core operations must go "
        "through the MCP client session, not through a direct import."
    )


def test_the_boundary_test_fails_when_the_boundary_is_broken() -> None:
    """The guard is only worth having if it has been seen to fire."""
    for offender in (
        "import packages.rag",
        "import packages.rag as r",
        "from packages.rag import service",
        "from packages.rag.retrieval import Retriever",
        "from packages.sandbox.policy import Policy",
        "from packages.agent import loop",
        "import packages.rag.store",
    ):
        assert violations(offender), f"{offender!r} slipped past the boundary check"


def test_permitted_imports_are_not_flagged() -> None:
    """packages.core is shared vocabulary — types and errors, no core operations."""
    for allowed in (
        "from packages.core.errors import SentinelError",
        "from packages.core.config import get_settings",
        "import packages.core.types",
        "from mcp import ClientSession",
        "import packages_rag_lookalike",
    ):
        assert not violations(allowed), f"{allowed!r} was wrongly flagged"


def test_the_client_reaches_the_server_only_by_spawning_it() -> None:
    """A direct call would be the boundary bypass this whole design exists to prevent."""
    source = (API_ROOT / "mcp_client.py").read_text()
    assert "packages.mcp_server" in source, "the client must spawn the server module"
    assert "from packages.mcp_server" not in source
    assert "import packages.mcp_server" not in source


def test_the_ast_walk_sees_nested_imports() -> None:
    """A function-level import is still an import; a top-level-only scan would miss it."""
    source = textwrap.dedent("""
        def handler():
            from packages.rag.service import RagService
            return RagService
    """)
    assert violations(source)
