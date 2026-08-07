"""The submission documents.

`AI_USAGE.md` is a required repository file and its absence is a submission-gate failure, so
its existence is asserted rather than assumed. The rest is the acceptance criterion for #34:
every limitation named in systemdesign.md appears in the README, so an evaluator reads it
rather than discovering it.
"""

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
README = (REPO_ROOT / "README.md").read_text()
AI_USAGE = (REPO_ROOT / "AI_USAGE.md").read_text()

# Each limitation the design records, and a phrase the README must contain for it. Written as
# the substance rather than a heading, so moving a section does not silently drop one.
LIMITATIONS = {
    "OS-level rather than namespace isolation": "OS-level",
    "the sandbox does not contain a hostile test file": "hostile test file",
    "RLIMIT_NPROC does not bind for root": "RLIMIT_NPROC",
    "static embeddings rather than a transformer": "Static embeddings",
    "line-window rather than AST code chunking": "AST",
    "no persistence across restarts": "survives a restart",
    "in-process rate limiting": "in-process",
    "one optional shared token, no users": "no users and no roles",
    "the Docker backend is not built": "not built",
}


@pytest.mark.parametrize(("limitation", "phrase"), LIMITATIONS.items())
def test_every_known_limitation_is_in_the_readme(limitation: str, phrase: str) -> None:
    """#34's acceptance criterion. A limitation the evaluator finds first is worth less than
    the same limitation stated up front."""
    assert phrase in README, f"the README does not mention: {limitation}"


def test_the_required_disclosure_file_exists_and_says_something() -> None:
    """Its absence is a submission-gate failure on its own."""
    assert (REPO_ROOT / "AI_USAGE.md").is_file()
    assert len(AI_USAGE) > 2000, "a stub disclosure is worse than a short honest one"
    assert "<!--" not in AI_USAGE, "the template comments are still in it"


def test_the_disclosure_names_what_was_not_verified() -> None:
    """The brief asks which parts were independently verified, which is only meaningful if
    the answer can be "not this part"."""
    assert "Not verified by me" in AI_USAGE
    assert "never been built" in AI_USAGE, "the unbuilt image has to be disclosed"
    assert "stand-in embedder" in AI_USAGE, "the eval caveat has to be disclosed"


def test_the_readme_carries_the_same_eval_caveat() -> None:
    """The measured number is quotable out of context; the caveat travels with it."""
    numbers = re.search(r"recall@1\s+([\d.]+)", README)
    assert numbers, "the README no longer reports a measured score"
    assert "stand-in embedder" in README
    assert "should be raised" in README


def test_the_readme_documents_the_one_command() -> None:
    for command in ("make install", "make check", "make dev"):
        assert command in README


def test_no_document_claims_a_commit_policy_the_history_contradicts() -> None:
    """This file said every commit was made by hand, and then more than twenty were not.

    A disclosure with a false line in it is worse than no disclosure, so the claim is
    checked against `git log` rather than left to be noticed.
    """
    import shutil
    import subprocess

    git = shutil.which("git")
    if git is None:
        pytest.skip("git not available")
    log = subprocess.run(
        [git, "log", "--format=%an"], cwd=REPO_ROOT, capture_output=True, text=True, check=False
    )
    if log.returncode != 0:
        pytest.skip("not a git checkout")

    authors = {line for line in log.stdout.split("\n") if line}
    if len(authors) > 1:
        assert "wrapper scripts" in AI_USAGE or "commit access" in AI_USAGE, (
            "the history has commits from more than one authoring mode; AI_USAGE.md must say so"
        )
    assert "all commits and pushes were\nmade by me" not in AI_USAGE
