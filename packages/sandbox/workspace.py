"""A disposable copy of the repository, and the containment rules for writing into it.

The original repository is **never opened for writing**. Every run happens against a copy
under /tmp, so a patch that corrupts the tree costs a directory rather than the user's work,
and "fail safely: preserve the original repository" is a property of the design rather than
of the patch applying cleanly.

Containment is checked twice, on purpose, because the two checks catch different things:

1. Lexically, before any I/O — `..` and absolute paths are refused without touching the
   filesystem, so a traversal attempt cannot even be observed by it.
2. After `realpath` — a symlink that resolves outside the workspace is refused even though
   its literal path looked fine.

Writes then use `O_NOFOLLOW`, which closes the gap between those two: a symlink created
*after* the check and before the open cannot be followed, because the kernel refuses.
"""

import errno
import os
import shutil
import uuid
from pathlib import Path
from types import TracebackType
from typing import IO, Self

from packages.core.errors import PolicyViolationError

from .policy import check_writable

# Never copied into the workspace. .git is the big one: a patch that edits .git/config or
# .git/hooks would be executing on the host the next time anyone used the real repository.
EXCLUDED = frozenset(
    {
        ".git",
        "__pycache__",
        ".venv",
        "node_modules",
        ".mypy_cache",
        ".ruff_cache",
        ".pytest_cache",
    }
)

# `.env` and everything beside it. Excluding the exact name only left `.env.local` and
# `.env.production` — the two spellings a real deployment actually uses — copied into a
# directory a sandboxed command can read.
EXCLUDED_PREFIXES = (".env",)


def _copy_regular_files_only(
    source: str, destination: str, *, follow_symlinks: bool = True
) -> None:
    """Copy a regular file; skip anything else rather than blocking on it.

    `shutil.copytree`'s default opens the source, so a FIFO left in the repository blocks
    until someone writes to it and a device node copies whatever it yields. Neither is source
    code, and either one turns every subsequent run into a failure with no obvious cause.
    """
    if not os.path.isfile(source) or os.path.islink(source):
        return
    shutil.copy2(source, destination, follow_symlinks=False)


def open_regular_file(target: Path, *, named: str, inside: str) -> IO[str]:
    """Open a file for writing, refusing to write *through* a symlink.

    `O_NOFOLLOW` is what closes the window between a containment check and the open: a
    symlink planted in between is refused by the kernel rather than by a check that has
    already run. It has to be given the unresolved path — `resolve()` returns where the link
    points, so opening that would follow it and O_NOFOLLOW would never see one.

    Returns the handle rather than writing, so a caller applying several files can get all of
    its failures out of the way before the first byte lands. **No `O_TRUNC`** for that reason:
    truncation happens at open, so opening the whole set first would still have emptied every
    earlier file when a later open failed. `truncate_and_write` does it at write time.

    Shared by the workspace and by the real-repository write, because the two had drifted:
    the copy refused this and the repository did not, which is the wrong way round.
    """
    flags = os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW
    try:
        descriptor = os.open(target, flags, 0o600)
    except OSError as exc:
        # ELOOP is the kernel refusing to follow a symlink. Anything else is a real
        # filesystem error and should not be reported as a policy violation.
        if exc.errno == errno.ELOOP:
            raise PolicyViolationError(
                f"{named!r} is a symlink and will not be written through",
                hint=f"a patch may only write regular files inside the {inside}",
                detail=str(exc),
            ) from exc
        raise
    return os.fdopen(descriptor, "w", encoding="utf-8")


def truncate_and_write(handle: IO[str], content: str) -> None:
    """Replace a file's contents through an already-open handle."""
    handle.truncate(0)
    handle.write(content)


def write_regular_file(target: Path, content: str, *, named: str, inside: str) -> None:
    with open_regular_file(target, named=named, inside=inside) as handle:
        truncate_and_write(handle, content)


class Workspace:
    """A copy-on-run workspace. Use as a context manager; the directory is removed on exit."""

    # Invariant #8: the environment is read only in packages/core/config.py. The caller
    # passes a root; the default is the one place Render guarantees is writable.
    DEFAULT_ROOT = Path("/tmp")  # noqa: S108 — the free tier has no persistent disk

    def __init__(self, source: Path, root: Path | None = None) -> None:
        self.source = source.resolve()
        self.path = ((root or self.DEFAULT_ROOT) / f"sf-ws-{uuid.uuid4().hex}").resolve()

    def __enter__(self) -> Self:
        self.create()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.cleanup()

    def create(self) -> Path:
        if not self.source.is_dir():
            raise PolicyViolationError(
                f"no repository to copy at {self.source}",
                hint="set REPO_PATH to an existing directory",
            )
        # Symlinks are dropped, not copied and not followed. Copying the link would carry a
        # live escape into the workspace; *following* it would copy /etc/passwd's contents
        # in under an innocuous filename, which is a disclosure rather than an escape. The
        # sandbox operates on regular files only.
        shutil.copytree(
            self.source,
            self.path,
            symlinks=True,
            ignore=self._ignore,
            copy_function=_copy_regular_files_only,
        )
        for path in list(self.path.rglob("*")):
            if path.is_symlink():
                path.unlink()
        return self.path

    @staticmethod
    def _ignore(directory: str, names: list[str]) -> set[str]:
        return {name for name in names if name in EXCLUDED or name.startswith(EXCLUDED_PREFIXES)}

    def grant_to(self, uid: int, gid: int) -> None:
        """Hand the copy to the unprivileged uid the sandbox will execute as.

        Only needed when the server runs as root and the child drops privileges; without it
        the child could not read the code it was asked to test.
        """
        os.chown(self.path, uid, gid)
        for path in self.path.rglob("*"):
            os.chown(path, uid, gid, follow_symlinks=False)

    def cleanup(self) -> None:
        shutil.rmtree(self.path, ignore_errors=True)

    # --- containment --------------------------------------------------------------

    def resolve(self, relative: str) -> Path:
        """Resolve a path inside the workspace, or refuse.

        Lexical check first so a traversal never reaches the filesystem, then realpath so a
        symlink that *resolves* outside is caught even though its literal path looked fine.
        """
        candidate = Path(relative)
        if candidate.is_absolute() or ".." in candidate.parts:
            raise PolicyViolationError(
                f"path {relative!r} escapes the workspace",
                hint="use a path relative to the repository root, without '..'",
            )

        resolved = (self.path / candidate).resolve()
        if resolved != self.path and self.path not in resolved.parents:
            raise PolicyViolationError(
                f"path {relative!r} resolves outside the workspace",
                hint="a symlink in the repository points out of the tree; it cannot be written",
            )
        return resolved

    def write(self, relative: str, content: str) -> Path:
        """Write a file, refusing anything policy forbids and refusing to follow a symlink.

        `O_NOFOLLOW` is what closes the window between resolve() and the open: a symlink
        planted in between is refused by the kernel rather than by a check that already ran.
        """
        check_writable(relative)
        self.resolve(relative)
        # The *unresolved* path, deliberately. resolve() returns where a symlink points, so
        # opening that would follow the link and O_NOFOLLOW would never see one — a patch
        # naming alias.py could silently rewrite whatever alias.py pointed at.
        target = self.path / relative
        target.parent.mkdir(parents=True, exist_ok=True)

        write_regular_file(target, content, named=relative, inside="workspace")
        return target

    def read(self, relative: str) -> str:
        target = self.resolve(relative)
        if target.is_symlink():
            raise PolicyViolationError(
                f"{relative!r} is a symlink",
                hint="the sandbox reads regular files only",
            )
        return target.read_text(encoding="utf-8")

    def relative_paths(self) -> list[str]:
        return sorted(
            str(path.relative_to(self.path))
            for path in self.path.rglob("*")
            if path.is_file() and not path.is_symlink()
        )
