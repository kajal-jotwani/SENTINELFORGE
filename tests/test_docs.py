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
    assert "ten questions over five documents" in AI_USAGE, "the eval's scale has to be disclosed"


def test_the_readme_reports_a_score_the_build_enforces() -> None:
    """A number in a README is quotable out of context. This one has to be a number the eval
    gate would actually fail on, or it is decoration.

    This used to assert the stand-in-embedder caveat travelled with the score. Now that the
    score is measured against real weights the useful guarantee is a different one: the README
    cannot quote a recall the committed floor does not defend.
    """
    import yaml

    floor = yaml.safe_load((REPO_ROOT / "eval" / "questions.yaml").read_text())["floor"]
    reported = re.search(r"recall@1\s+([\d.]+)", README)
    assert reported, "the README no longer reports a measured score"
    assert float(reported.group(1)) >= floor["recall_at_1"], (
        "the README quotes a recall@1 below the floor the build enforces"
    )
    # The scale travels with the number, because ten questions on five documents is a sanity
    # gate and a bare 1.000 reads as a benchmark result.
    assert "sanity gate, not a benchmark" in README


def test_the_readme_documents_the_one_command() -> None:
    for command in ("make install", "make check", "make dev"):
        assert command in README
