"""Unified diffs, generated as text but never trusted as text.

A diff arriving from a model is an *assertion* about a change, not the change. Everything
here exists to turn that assertion into something checkable before it is allowed near a
file:

- Every path it names is resolved and confined to the repository root, so a hunk targeting
  `../../etc/passwd` is refused at parse time rather than at write time.
- Every path is checked against the files the task declared it would touch, so a patch that
  quietly edits a fourth file while claiming to edit three is a validation failure.
- Every hunk is checked against the *current* content, so a diff built from a stale read
  fails instead of applying to text it was not written for.

**Application is all-or-nothing.** Files are rendered in memory, the whole set is validated,
and only then is anything written. A patch that fails on its third file leaves the first two
untouched — the alternative is a repository in a state neither the model nor the user asked
for, which is worse than either the old or the new version.

The `patch_id` is `sha256(diff)`, which is also what the approval token binds to (§8.4). The
identity of a change *is* its content, so there is nothing to swap between review and apply.
"""

import hashlib
import re
from collections.abc import Callable
from pathlib import PurePosixPath

from pydantic import BaseModel, ConfigDict, Field

from packages.core.errors import InvalidInputError, NotFoundError

_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


class Hunk(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    old_start: int
    old_count: int
    new_start: int
    new_count: int
    lines: tuple[str, ...]


class FilePatch(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    path: str
    hunks: tuple[Hunk, ...]
    is_new_file: bool = False


class ParsedPatch(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    patch_id: str
    files: tuple[FilePatch, ...]

    @property
    def touched_files(self) -> tuple[str, ...]:
        return tuple(file.path for file in self.files)


def patch_id(diff: str) -> str:
    """The identity of a change is its content, so a re-plan cannot reuse an old approval."""
    return hashlib.sha256(diff.encode("utf-8")).hexdigest()


def _exists(reader: Callable[[str], str], path: str) -> bool:
    """Whether the repository already has this file, asked through the same reader.

    Fails *closed*: only a plain "no such file" counts as absent. Treating every exception as
    absent reopened the hole this guards — a latin-1 `.py` or a `.json` with non-UTF-8 bytes
    raises `UnicodeDecodeError`, and the file was then silently replaced by a diff showing
    only additions. A file that exists but cannot be read is still a file that exists, and
    the honest answer for it is "not new".
    """
    try:
        reader(path)
    except FileNotFoundError:
        return False
    except NotFoundError:
        return False
    except Exception:
        return True  # unreadable, not absent
    return True


def _clean_path(raw: str) -> str:
    """Strip the a/ and b/ prefixes git writes, and refuse anything that leaves the root."""
    candidate = raw.strip().split("\t")[0].strip()
    if candidate.startswith(("a/", "b/")):
        candidate = candidate[2:]

    path = PurePosixPath(candidate)
    if path.is_absolute() or ".." in path.parts or not candidate:
        raise InvalidInputError(
            f"diff targets a path outside the repository: {raw.strip()!r}",
            hint="patches may only touch files inside the repository root",
        )
    return str(path)


def parse(diff: str) -> ParsedPatch:
    """Parse a unified diff into a structure, refusing anything malformed.

    Refusing early matters more than parsing generously: a diff we could not fully
    understand is a diff we cannot promise anything about.
    """
    if not diff.strip():
        raise InvalidInputError(
            "the diff is empty",
            hint="propose a change, or report that no change is needed",
        )

    files: list[FilePatch] = []
    current_path: str | None = None
    is_new = False
    hunks: list[Hunk] = []
    hunk_header: Hunk | None = None
    hunk_lines: list[str] = []

    def close_hunk() -> None:
        nonlocal hunk_header, hunk_lines
        if hunk_header is not None:
            hunks.append(hunk_header.model_copy(update={"lines": tuple(hunk_lines)}))
        hunk_header, hunk_lines = None, []

    def close_file() -> None:
        nonlocal current_path, hunks, is_new
        close_hunk()
        if current_path is not None:
            if not hunks:
                raise InvalidInputError(
                    f"{current_path}: the diff names a file but changes nothing in it",
                    hint="remove the file from the diff, or include a hunk",
                )
            files.append(FilePatch(path=current_path, hunks=tuple(hunks), is_new_file=is_new))
        current_path, hunks, is_new = None, [], False

    for line in diff.splitlines():
        if line.startswith("--- "):
            close_file()
            is_new = line[4:].strip() in {"/dev/null", "a/dev/null"}
            continue
        if line.startswith("+++ "):
            current_path = _clean_path(line[4:])
            continue

        header = _HUNK.match(line)
        if header:
            if current_path is None:
                raise InvalidInputError(
                    "the diff contains a hunk before any file header",
                    hint="every hunk must follow a --- / +++ pair",
                )
            close_hunk()
            hunk_header = Hunk(
                old_start=int(header.group(1)),
                old_count=int(header.group(2) or 1),
                new_start=int(header.group(3)),
                new_count=int(header.group(4) or 1),
                lines=(),
            )
            continue

        if hunk_header is not None and line[:1] in {" ", "+", "-", ""}:
            hunk_lines.append(line if line else " ")

    close_file()

    if not files:
        raise InvalidInputError(
            "the diff contains no file headers",
            hint="use unified diff format: '--- a/path' then '+++ b/path' then '@@' hunks",
        )
    return ParsedPatch(patch_id=patch_id(diff), files=tuple(files))


class PatchValidationError(InvalidInputError):
    """A diff that cannot be applied truthfully. Never partially applied."""


def render(original: str, file_patch: FilePatch) -> str:
    """Apply one file's hunks in memory, checking every context line as it goes.

    Context and removed lines must match what is actually there. That check is what makes a
    diff built from a stale read fail loudly instead of applying to text it was never
    written against.
    """
    source = original.splitlines()
    result: list[str] = []
    cursor = 0

    for hunk in file_patch.hunks:
        # A new-file hunk is headed `@@ -0,0 +1,N @@`, so old_start is 0 and means
        # 'the beginning of nothing' rather than line -1.
        start = max(hunk.old_start - 1, 0)
        if start < cursor:
            raise PatchValidationError(
                f"{file_patch.path}: hunks are out of order or overlap at line {hunk.old_start}",
                hint="regenerate the diff from the current file contents",
            )
        if start > len(source):
            raise PatchValidationError(
                f"{file_patch.path}: hunk starts at line {hunk.old_start}, "
                f"but the file has {len(source)} lines",
                hint="the file changed since the diff was generated; re-read it and retry",
            )

        result.extend(source[cursor:start])
        cursor = start

        for line in hunk.lines:
            marker, text = line[:1], line[1:]
            if marker == "+":
                result.append(text)
            elif marker in {" ", "-"}:
                if cursor >= len(source):
                    raise PatchValidationError(
                        f"{file_patch.path}: the diff expects more lines than the file has",
                        hint="the file changed since the diff was generated; re-read it and retry",
                    )
                if source[cursor] != text:
                    # The line number, not the line. `PatchValidationError.message` goes
                    # verbatim into the MCP envelope and the HTTP body, and this ran on file
                    # content with no extension restriction — so echoing what was *found*
                    # made `propose_patch` a line-by-line read oracle for anything under the
                    # repository root, `.env` included, through a channel the secret scanner
                    # never sees. The caller wrote the expectation; only the actual is news,
                    # and it is the half that cannot be shown.
                    raise PatchValidationError(
                        f"{file_patch.path}: line {cursor + 1} does not match the diff "
                        f"(expected {text!r})",
                        hint="the file changed since the diff was generated; re-read it and retry",
                    )
                if marker == " ":
                    result.append(text)
                cursor += 1

    result.extend(source[cursor:])
    return "\n".join(result) + ("\n" if original.endswith("\n") or not original else "")


class ValidatedPatch(BaseModel):
    """A patch that has been checked against real content and may now be written."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    patch_id: str
    files: dict[str, str] = Field(description="path -> full new content")
    touched_files: tuple[str, ...]


def validate(
    diff: str,
    read_file: "object",
    *,
    declared_files: tuple[str, ...] | None = None,
) -> ValidatedPatch:
    """Parse, confine, and render every file — then return, having written nothing.

    `read_file` is a callable taking a repository-relative path and returning its current
    text, or raising if it does not exist. Passing it in rather than reading directly keeps
    this module free of any notion of *which* filesystem, so the same validation runs
    against a sandbox workspace and against the real repository.
    """
    from typing import cast

    reader = cast(Callable[[str], str], read_file)
    parsed = parse(diff)

    if declared_files is not None:
        declared = set(declared_files)
        undeclared = [path for path in parsed.touched_files if path not in declared]
        if undeclared:
            # A patch editing a file it did not declare is the shape of a change smuggled
            # alongside one the user reviewed.
            raise PatchValidationError(
                f"the diff touches files the task did not declare: {sorted(undeclared)}",
                hint=f"declared target files were {sorted(declared)}",
            )

    rendered: dict[str, str] = {}
    for file_patch in parsed.files:
        if file_patch.is_new_file:
            # `--- /dev/null` says "this file does not exist yet", and the renderer takes it
            # at its word: it starts from an empty original, so the result *replaces* the
            # file rather than adding to it. The diff a human sees has no `-` lines and no
            # context, so nothing in what they approved says anything was destroyed —
            # measured, a 500-line conftest.py replaced by a one-line diff showing only
            # additions. The token is bound to the diff, and the diff was not true.
            if _exists(reader, file_patch.path):
                raise PatchValidationError(
                    f"{file_patch.path}: the diff creates this file, but it already exists",
                    hint=(
                        "regenerate the diff against the current file so the removed lines "
                        "are visible in what gets approved"
                    ),
                )
            original = ""
        else:
            try:
                original = reader(file_patch.path)
            except Exception as exc:
                raise PatchValidationError(
                    f"{file_patch.path}: cannot be read, so the diff cannot be checked",
                    hint="inspect the repository and regenerate the diff against what is there",
                    detail=str(exc),
                ) from exc
        rendered[file_patch.path] = render(original, file_patch)

    return ValidatedPatch(
        patch_id=parsed.patch_id,
        files=rendered,
        touched_files=parsed.touched_files,
    )


def build(path: str, original: str, updated: str, context: int = 3) -> str:
    """Produce a unified diff. Used by the deterministic provider and by tests."""
    import difflib

    return "".join(
        difflib.unified_diff(
            original.splitlines(keepends=True),
            updated.splitlines(keepends=True),
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
            n=context,
        )
    )
