"""What the sandbox is allowed to do, in one place.

Every control here is an allowlist. That is the whole design position: an allowlist fails
closed when someone invents a new attack, a denylist fails open. The command allowlist in
particular is why "arbitrary host command execution" — the brief's explicit disqualification
condition — is not reachable, rather than filtered for.

Two rules that are not negotiable and are asserted by tests:

- **argv arrays, never a shell.** `shell=True` does not appear anywhere in this package.
  Passing an argv array removes shell metacharacter injection as a *category*: `; rm -rf /`
  in an argument is a literal argument, not a second command. Filtering for metacharacters
  would be an endless list; not having a shell is one decision.
- **The first element of argv is matched against the allowlist by basename**, so
  `/usr/bin/../../bin/sh` cannot masquerade as an allowed interpreter.
"""

from enum import StrEnum
from pathlib import PurePosixPath

from pydantic import BaseModel, ConfigDict, Field

from packages.core.errors import PolicyViolationError

# `python`, `pytest` and `node` are the language workflows the brief asks for. `ls` and
# `cat` make a failure diagnosable from inside the sandbox. Nothing here can open a socket,
# which is the second half of the network control added in #16: no curl, no wget, no ssh,
# no nc, and no shell to compose them with.
ALLOWED_COMMANDS = frozenset({"python", "python3", "pytest", "node", "ls", "cat"})

# `python -m X` runs X's `__main__`, and several stdlib modules take arbitrary source on the
# command line — `timeit -s`, `pdb`, `http.server`, `venv`. Allowing `-m` unconditionally
# while gating `-c` gates the spelling rather than the capability.
ALLOWED_MODULES = frozenset({"pytest", "unittest"})

# `ls` and `cat` exist to make a failed run diagnosable from inside the workspace. Given a
# host path they are a file-read primitive instead — `/proc/<parent>/environ` is where the
# server's own environment lives, which is the one thing the environment allowlist is there
# to keep out of the child.
READ_ONLY_COMMANDS = frozenset({"ls", "cat"})

# Extensions a patch may create or modify inside the workspace. A patch that writes a .so,
# a .pth or a dotfile is not a code change, whatever it claims to be.
WRITABLE_SUFFIXES = frozenset(
    {
        ".py",
        ".md",
        ".txt",
        ".json",
        ".js",
        ".ts",
        ".tsx",
        ".jsx",
        ".toml",
        ".cfg",
        ".ini",
        ".yaml",
        ".yml",
    }
)

# Copied into the workspace but never writable: a test runner reads these, and a patch that
# edits them is changing how it is judged rather than what it is judged on.
PROTECTED_NAMES = frozenset({"pytest.ini", "conftest.py", "pyproject.toml", "setup.cfg", "tox.ini"})


class RiskClass(StrEnum):
    """How much consent an action needs before it runs."""

    SAFE = "safe"
    HIGH_RISK = "high_risk"
    DENIED = "denied"


class Limits(BaseModel):
    """Resource ceilings, all enforced by the kernel rather than by cooperation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    wall_timeout_s: int = Field(default=30, gt=0)
    cpu_seconds: int = Field(default=20, gt=0)
    memory_mb: int = Field(default=192, gt=0)
    max_processes: int = Field(default=64, gt=0)
    max_file_size_mb: int = Field(default=8, gt=0)
    max_open_files: int = Field(default=64, gt=0)
    max_output_bytes: int = Field(default=262_144, gt=0)


def classify(argv: list[str]) -> RiskClass:
    """Decide whether an argv array may run, needs approval, or is refused outright."""
    if not argv:
        return RiskClass.DENIED

    # basename, so /usr/bin/../../bin/sh cannot masquerade as an allowed interpreter.
    program = PurePosixPath(argv[0]).name
    if program not in ALLOWED_COMMANDS:
        return RiskClass.DENIED

    # `python -c` is a full interpreter with an arbitrary program on the command line. It is
    # the language workflow the brief asks for, so it is not denied — but it is the one
    # allowed shape that can express anything, so it needs a human.
    if program.startswith("python") and "-c" in argv[1:]:
        return RiskClass.HIGH_RISK

    if program.startswith("python") and (module := _module_argument(argv)) is not None:
        return RiskClass.SAFE if module in ALLOWED_MODULES else RiskClass.HIGH_RISK

    if program in READ_ONLY_COMMANDS and any(_escapes_workspace(arg) for arg in argv[1:]):
        return RiskClass.DENIED

    return RiskClass.SAFE


def _module_argument(argv: list[str]) -> str | None:
    """The module name in `python -m NAME`, or None if there is no `-m`."""
    for index, argument in enumerate(argv[1:], start=1):
        if argument == "-m":
            return argv[index + 1] if index + 1 < len(argv) else ""
        if argument.startswith("-m") and len(argument) > 2:
            return argument[2:]
    return None


def _escapes_workspace(argument: str) -> bool:
    """A path argument that could name something outside the workspace.

    Options are left alone; the child's cwd is the workspace, so a relative path with no
    `..` cannot leave it.
    """
    if argument.startswith("-"):
        return False
    path = PurePosixPath(argument)
    return path.is_absolute() or ".." in path.parts


def check_command(argv: list[str]) -> RiskClass:
    """Raise on a denied command; return the risk class otherwise.

    The error names the allowlist, because a caller that guessed wrong needs to know what
    the real options are rather than that its guess failed.
    """
    risk = classify(argv)
    if risk is not RiskClass.DENIED:
        return risk

    attempted = PurePosixPath(argv[0]).name if argv else "(empty)"
    if attempted in READ_ONLY_COMMANDS:
        raise PolicyViolationError(
            f"{attempted} may only read paths inside the workspace",
            hint="pass a path relative to the repository root, with no '..'",
        )
    raise PolicyViolationError(
        f"command {attempted!r} is not on the sandbox allowlist",
        hint=f"allowed commands are {', '.join(sorted(ALLOWED_COMMANDS))}",
    )


def check_writable(relative_path: str) -> None:
    """Refuse a write the workspace should never accept, before any I/O happens."""
    path = PurePosixPath(relative_path)

    if path.is_absolute() or ".." in path.parts:
        raise PolicyViolationError(
            f"path {relative_path!r} escapes the workspace",
            hint="use a path relative to the repository root, without '..'",
        )

    if path.name in PROTECTED_NAMES:
        raise PolicyViolationError(
            f"{path.name} configures how the tests run and may not be patched",
            hint="change the code under test, not the harness that judges it",
        )

    if path.suffix.lower() not in WRITABLE_SUFFIXES:
        raise PolicyViolationError(
            f"{relative_path!r} is not a writable file type",
            hint=f"writable extensions are {', '.join(sorted(WRITABLE_SUFFIXES))}",
        )

    # A dotfile is configuration, not source. .env, .npmrc and .git/config are all the same
    # shape of problem: they change the environment rather than the program.
    if any(part.startswith(".") for part in path.parts):
        raise PolicyViolationError(
            f"{relative_path!r} is a hidden path",
            hint="patches may only touch visible source files",
        )
