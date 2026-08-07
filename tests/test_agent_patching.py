"""Diff parsing, validation and application.

The property under test throughout: **nothing is written until everything validates.** A
patch that fails on its third file must leave the first two untouched, because a repository
in a state neither the model nor the user asked for is worse than either version of it.
"""

from collections.abc import Callable
from pathlib import Path

import pytest

from packages.agent.patching import (
    PatchValidationError,
    build,
    parse,
    patch_id,
    render,
    validate,
)
from packages.core.errors import InvalidInputError
from packages.sandbox.workspace import Workspace

ORIGINAL = """def average_word_length(text):
    words = text.split()
    return sum(len(w) for w in words) / len(words)
"""

FIXED = """def average_word_length(text):
    if not text:
        raise ValueError("text must not be empty")
    words = text.split()
    return sum(len(w) for w in words) / len(words)
"""


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    source = tmp_path / "repo"
    (source / "textstats").mkdir(parents=True)
    (source / "textstats" / "analyze.py").write_text(ORIGINAL)
    (source / "README.md").write_text("# textstats\n")
    return source


def reader_for(root: Path) -> Callable[[str], str]:
    def read(path: str) -> str:
        return (root / path).read_text()

    return read


# --- parsing ------------------------------------------------------------------------------


def test_a_generated_diff_round_trips() -> None:
    diff = build("textstats/analyze.py", ORIGINAL, FIXED)
    parsed = parse(diff)

    assert parsed.touched_files == ("textstats/analyze.py",)
    assert parsed.files[0].hunks


def test_applying_a_generated_diff_reproduces_the_target() -> None:
    """The strongest property parsing can have: build then render is identity."""
    diff = build("textstats/analyze.py", ORIGINAL, FIXED)
    assert render(ORIGINAL, parse(diff).files[0]) == FIXED


def test_the_patch_id_is_the_hash_of_the_diff() -> None:
    """Which is what the approval token binds to, so there is nothing to swap."""
    diff = build("a.py", ORIGINAL, FIXED)
    assert parse(diff).patch_id == patch_id(diff)
    assert patch_id(diff) != patch_id(diff + " ")


@pytest.mark.parametrize(
    "bad",
    ["", "   \n\n  ", "not a diff at all", "@@ -1,1 +1,1 @@\n+orphan hunk\n"],
)
def test_a_malformed_diff_is_refused_with_a_hint(bad: str) -> None:
    with pytest.raises(InvalidInputError) as excinfo:
        parse(bad)
    assert excinfo.value.hint


def test_a_file_header_with_no_hunk_is_refused() -> None:
    with pytest.raises(InvalidInputError):
        parse("--- a/x.py\n+++ b/x.py\n")


def test_a_multi_file_diff_is_parsed_as_multiple_files() -> None:
    diff = build("a.py", "one\n", "two\n") + build("b.py", "three\n", "four\n")
    assert parse(diff).touched_files == ("a.py", "b.py")


# --- path confinement -----------------------------------------------------------------------


@pytest.mark.parametrize(
    "target",
    ["../../etc/passwd", "/etc/passwd", "a/../../../root/.ssh/authorized_keys", "../outside.py"],
)
def test_a_diff_targeting_a_path_outside_the_repository_is_refused(target: str) -> None:
    """Refused at parse time, before any filesystem is consulted."""
    diff = f"--- a/x.py\n+++ b/{target}\n@@ -1,1 +1,1 @@\n-a\n+b\n"
    with pytest.raises(InvalidInputError) as excinfo:
        parse(diff)
    assert "outside the repository" in excinfo.value.message


def test_the_git_prefixes_are_stripped_but_the_path_is_not_otherwise_trusted() -> None:
    assert parse(build("src/x.py", "a\n", "b\n")).touched_files == ("src/x.py",)


# --- declared files -------------------------------------------------------------------------


def test_a_diff_touching_an_undeclared_file_is_refused(repo: Path) -> None:
    """The shape of a change smuggled alongside one the user reviewed."""
    diff = build("textstats/analyze.py", ORIGINAL, FIXED) + build(
        "README.md", "# textstats\n", "# textstats\n\nsee config\n"
    )

    with pytest.raises(PatchValidationError) as excinfo:
        validate(diff, reader_for(repo), declared_files=("textstats/analyze.py",))
    assert "README.md" in excinfo.value.message


def test_a_diff_within_its_declared_files_is_accepted(repo: Path) -> None:
    diff = build("textstats/analyze.py", ORIGINAL, FIXED)
    result = validate(diff, reader_for(repo), declared_files=("textstats/analyze.py",))
    assert result.files["textstats/analyze.py"] == FIXED


# --- staleness ------------------------------------------------------------------------------


def test_a_diff_built_from_stale_content_is_refused(repo: Path) -> None:
    """The check that stops a diff applying to text it was never written against."""
    diff = build("textstats/analyze.py", ORIGINAL, FIXED)
    (repo / "textstats" / "analyze.py").write_text("def average_word_length(text):\n    pass\n")

    with pytest.raises(PatchValidationError) as excinfo:
        validate(diff, reader_for(repo))
    assert "changed since the diff was generated" in excinfo.value.hint


def test_a_context_line_that_does_not_match_is_refused() -> None:
    diff = "--- a/x.py\n+++ b/x.py\n@@ -1,2 +1,3 @@\n context that is wrong\n+added\n"
    with pytest.raises(PatchValidationError):
        render("actual first line\nsecond\n", parse(diff).files[0])


def test_a_hunk_past_the_end_of_the_file_is_refused() -> None:
    diff = "--- a/x.py\n+++ b/x.py\n@@ -900,1 +900,2 @@\n a\n+b\n"
    with pytest.raises(PatchValidationError) as excinfo:
        render("only one line\n", parse(diff).files[0])
    assert "has 1 lines" in excinfo.value.message


def test_a_missing_file_is_a_validation_failure_not_a_crash(repo: Path) -> None:
    diff = build("textstats/absent.py", "a\n", "b\n")
    with pytest.raises(PatchValidationError) as excinfo:
        validate(diff, reader_for(repo))
    assert "cannot be read" in excinfo.value.message


def test_a_new_file_needs_no_existing_content(repo: Path) -> None:
    diff = (
        "--- /dev/null\n+++ b/textstats/new_module.py\n@@ -0,0 +1,2 @@\n+import sys\n+print(sys)\n"
    )
    result = validate(diff, reader_for(repo))
    assert result.files["textstats/new_module.py"] == "import sys\nprint(sys)\n"


# --- all-or-nothing ---------------------------------------------------------------------------


def test_validation_writes_nothing_at_all(repo: Path) -> None:
    """It returns rendered content; the caller decides when anything reaches disk."""
    before = (repo / "textstats" / "analyze.py").read_text()
    validate(build("textstats/analyze.py", ORIGINAL, FIXED), reader_for(repo))
    assert (repo / "textstats" / "analyze.py").read_text() == before


def test_a_patch_failing_on_its_second_file_leaves_the_first_untouched(repo: Path) -> None:
    """The property this module exists for.

    A repository in a state neither the model nor the user asked for is worse than either
    the old version or the new one.
    """
    good = build("textstats/analyze.py", ORIGINAL, FIXED)
    stale = "--- a/README.md\n+++ b/README.md\n@@ -1,1 +1,2 @@\n wrong context line\n+added\n"

    with pytest.raises(PatchValidationError):
        validate(good + stale, reader_for(repo))

    assert (repo / "textstats" / "analyze.py").read_text() == ORIGINAL
    assert (repo / "README.md").read_text() == "# textstats\n"


def test_original_repo_unmodified(repo: Path, tmp_path: Path) -> None:
    """Threat row 18, at the patch layer: a malformed patch changes nothing."""
    before = {p.relative_to(repo): p.read_bytes() for p in repo.rglob("*") if p.is_file()}

    for malformed in (
        "--- a/textstats/analyze.py\n+++ b/../../etc/passwd\n@@ -1,1 +1,1 @@\n-a\n+b\n",
        "--- a/textstats/analyze.py\n+++ b/textstats/analyze.py\n@@ -1,1 +1,1 @@\n-nope\n+b\n",
        "garbage that is not a diff",
    ):
        with pytest.raises(InvalidInputError):
            validate(malformed, reader_for(repo))

    after = {p.relative_to(repo): p.read_bytes() for p in repo.rglob("*") if p.is_file()}
    assert after == before


def test_a_validated_patch_applies_through_the_workspace(repo: Path, tmp_path: Path) -> None:
    """End to end: validate against the copy, write through the policy-checked API."""
    with Workspace(repo, root=tmp_path) as workspace:
        result = validate(
            build("textstats/analyze.py", ORIGINAL, FIXED),
            lambda path: workspace.read(path),
        )
        for path, content in result.files.items():
            workspace.write(path, content)

        assert "must not be empty" in workspace.read("textstats/analyze.py")
        assert (repo / "textstats" / "analyze.py").read_text() == ORIGINAL


def test_a_file_that_cannot_be_read_is_not_treated_as_absent() -> None:
    """The `/dev/null` guard asks the reader whether the file exists. Treating *every*
    exception as "absent" reopened the hole it was added to close: a latin-1 `.py` or a
    `.json` with non-UTF-8 bytes raises `UnicodeDecodeError`, and the file was then replaced
    by a diff showing only additions — 500 lines destroyed with nothing in the approved diff
    saying so.

    A file that exists but cannot be read is still a file that exists.
    """

    def undecodable(_path: str) -> str:
        raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")

    creating = "--- /dev/null\n+++ b/legacy.py\n@@ -0,0 +1,1 @@\n+import os\n"
    with pytest.raises(PatchValidationError, match="already exists"):
        validate(creating, undecodable)


def test_a_genuinely_new_file_is_still_creatable() -> None:
    """The other direction: failing closed must not stop the create flow."""

    def missing(path: str) -> str:
        raise FileNotFoundError(path)

    creating = "--- /dev/null\n+++ b/brand_new.py\n@@ -0,0 +1,1 @@\n+x = 1\n"
    assert validate(creating, missing).files == {"brand_new.py": "x = 1\n"}
