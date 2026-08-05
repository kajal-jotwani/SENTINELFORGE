"""Structural guarantees for the repository itself.

These map to the two acceptance criteria of issue #1: the module layout exists and is
importable, and no secret material is present in tracked files.
"""

import importlib
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

PACKAGES = [
    "packages.core",
    "packages.rag",
    "packages.sandbox",
    "packages.agent",
    "packages.mcp_server",
    "services.api",
]

# Shapes of real credentials. .env.example holds empty placeholders, so a match here
# means something was pasted in rather than referenced from the environment.
SECRET_PATTERNS = [
    (re.compile(r"sk-ant-[A-Za-z0-9_-]{8,}"), "Anthropic API key"),
    (re.compile(r"gsk_[A-Za-z0-9]{20,}"), "Groq API key"),
    (re.compile(r"AKIA[0-9A-Z]{16}"), "AWS access key id"),
    (re.compile(r"ghp_[A-Za-z0-9]{20,}"), "GitHub personal access token"),
    (re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"), "private key"),
]


@pytest.mark.parametrize("module", PACKAGES)
def test_package_is_importable(module: str) -> None:
    assert importlib.import_module(module) is not None


def test_env_example_documents_no_real_values() -> None:
    """Every assignment in .env.example must be empty or a non-credential default."""
    text = (REPO_ROOT / ".env.example").read_text()
    for pattern, label in SECRET_PATTERNS:
        assert not pattern.search(text), f"{label} found in .env.example"


def _tracked_files() -> list[Path]:
    git = shutil.which("git")
    if git is None:
        pytest.skip("git not available")
    result = subprocess.run(
        [git, "ls-files", "-z"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return [REPO_ROOT / name for name in result.stdout.split("\0") if name]


def test_no_secrets_in_tracked_files() -> None:
    findings: list[str] = []
    for path in _tracked_files():
        if path == Path(__file__) or not path.is_file():
            continue
        try:
            content = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for pattern, label in SECRET_PATTERNS:
            if pattern.search(content):
                findings.append(f"{label} in {path.relative_to(REPO_ROOT)}")
    assert not findings, f"secret material in tracked files: {findings}"
