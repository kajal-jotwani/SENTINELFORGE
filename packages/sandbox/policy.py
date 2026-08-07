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

from dataclasses import dataclass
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

# Which of those actually run a test suite. `tests_passed` is rendered from this and an exit
# code together, so `ls` returning 0 is a successful command rather than a passing suite.
TEST_RUNNER_MODULES = frozenset({"pytest", "unittest"})

# Each of these stops CPython importing `sitecustomize`, which is where the socket block
# lives. `-I` implies `-E` and `-s`; `-S` skips `site` entirely. Denied rather than escalated:
# a run with the network control silently absent is not something to ask a human to approve.
NETBLOCK_DEFEATING_FLAGS = "IES"

# Short options that change nothing a control depends on, so a command carrying one is still
# ordinary. Anything not here fails closed, which is the right default for a list nobody will
# remember to update.
INERT_INTERPRETER_FLAGS = "buOqvW"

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

    if program.startswith("python"):
        risk = _classify_interpreter(argv)
        if risk is not RiskClass.SAFE:
            return risk

    # Every command, not only `ls` and `cat`. `pytest /tmp/elsewhere` imports and executes a
    # host file, and `python /etc/passwd` echoes one back in a SyntaxError.
    if any(_escapes_workspace(argument) for argument in argv[1:]):
        return RiskClass.DENIED

    return RiskClass.SAFE


@dataclass(frozen=True)
class _Interpreter:
    """What a `python ...` command line actually asks for."""

    inline_source: bool = False  # -c, in any spelling
    module: str | None = None  # -m X, joined or separate
    unknown_flag: bool = False  # an option not on the inert list
    defeats_netblock: bool = False  # -I, -E or -S


def _parse_interpreter(argv: list[str]) -> _Interpreter:
    """Read a `python` command line the way CPython does.

    One parser, because the risk gate and `runs_tests` must never disagree about what a
    command line does — a second walk written separately is how `-Smtimeit` got past a gate
    that was checking for the token `-m`.

    CPython clusters short options, and `-c`/`-m` end the option string and take everything
    after them as their argument, joined (`-mpytest`) or separate (`-m pytest`).
    """
    for index, word in enumerate(argv[1:], start=1):
        if word == "--" or not word.startswith("-"):
            break  # a script path; the containment check covers it
        if word.startswith("--"):
            return _Interpreter(unknown_flag=True)

        letters = word[1:]
        if set(letters) & set(NETBLOCK_DEFEATING_FLAGS):
            return _Interpreter(defeats_netblock=True)

        for position, letter in enumerate(letters):
            if letter == "c":
                return _Interpreter(inline_source=True)
            if letter == "m":
                joined = letters[position + 1 :]
                return _Interpreter(
                    module=joined or (argv[index + 1] if index + 1 < len(argv) else "")
                )
            if letter not in INERT_INTERPRETER_FLAGS:
                return _Interpreter(unknown_flag=True)

    return _Interpreter()


def _classify_interpreter(argv: list[str]) -> RiskClass:
    """How much consent a `python ...` invocation needs, from its actual option grammar.

    Matching `"-c"` as a token is not enough, and the gap is not academic: `-Ic`, `-Sc` and
    `-Smtimeit` all take a program on the command line and none of them equals `-c` or
    starts with `-m`. Measured — `python -Ic '<any source>'` classified as SAFE and ran.

    `-I`, `-E` and `-S` are denied outright rather than escalated, because they are not a
    capability the caller might reasonably want approved: each one stops CPython importing
    `sitecustomize`, which is where the socket block lives (§8.1). A run with the network
    control silently absent is worse than a refused one.
    """
    parsed = _parse_interpreter(argv)
    if parsed.defeats_netblock:
        return RiskClass.DENIED
    if parsed.inline_source or parsed.unknown_flag:
        return RiskClass.HIGH_RISK  # unrecognised: fail closed
    if parsed.module is not None:
        return RiskClass.SAFE if parsed.module in ALLOWED_MODULES else RiskClass.HIGH_RISK
    return RiskClass.SAFE


def runs_tests(argv: list[str]) -> bool:
    """Whether this command invokes a test runner at all.

    `tests_passed` needs both this and a zero exit code. Without it the field means "the
    command succeeded", so `run_sandbox(["ls"])` reports a passing suite for a command that
    ran no tests — which is the fabricated result the brief disqualifies on, produced by the
    system itself rather than by a model claiming one.
    """
    if not argv:
        return False

    program = PurePosixPath(argv[0]).name
    if program == "pytest":
        return True
    if program.startswith("python"):
        return _parse_interpreter(argv).module in TEST_RUNNER_MODULES
    if program == "node":
        return "--test" in argv[1:]
    return False


def _escapes_workspace(argument: str) -> bool:
    """A path argument that could name something outside the workspace.

    Options are left alone; the child's cwd is the workspace, so a relative path with no
    `..` cannot leave it. Symlinks planted inside are handled at copy time — `Workspace`
    unlinks every symlink after the copy rather than following it.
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

    # Which rule fired, not just that one did. "python is not on the allowlist" is false and
    # unactionable when the real objection was a flag or a path.
    if attempted not in ALLOWED_COMMANDS:
        raise PolicyViolationError(
            f"command {attempted!r} is not on the sandbox allowlist",
            hint=f"allowed commands are {', '.join(sorted(ALLOWED_COMMANDS))}",
        )

    escaping = [argument for argument in argv[1:] if _escapes_workspace(argument)]
    if escaping:
        raise PolicyViolationError(
            f"{attempted} may only reach paths inside the workspace, not {escaping[0]!r}",
            hint="pass a path relative to the repository root, with no '..'",
        )

    raise PolicyViolationError(
        f"{attempted} may not be run with {', '.join('-' + f for f in NETBLOCK_DEFEATING_FLAGS)}",
        hint="those flags stop CPython loading the sandbox's socket block; drop them",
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
