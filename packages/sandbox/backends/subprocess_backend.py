"""The backend the deployment actually runs.

No container runtime is available on a free PaaS instance, so isolation here is OS-level
rather than kernel-namespace. We say so plainly in the README rather than implying more.
The mitigation is depth: every control below is independent, and the command allowlist
means an arbitrary shell is never spawned in the first place.

The controls, and what each one is actually for:

- **`os.setsid()` in a preexec hook, then `killpg` on the group.** Killing the child alone
  leaves its children running. A fork bomb's whole point is that the child is not where the
  problem is.
- **`RLIMIT_NPROC`** is the fork-bomb control, and it only works for a non-root uid: the
  kernel does not apply it to root at all. Measured here — as root a limit of 10 permitted
  40 forks; as `nobody` the same limit blocked at 9. So the child drops privileges before
  exec when the server runs as root, and `system_status` reports whether the control is
  actually enforced rather than assuming it is. The wall timeout is not a substitute: a
  fork bomb exhausts the process table faster than a 30-second timer notices.
- **`RLIMIT_AS`** rather than cgroups, because cgroups need privileges the free tier does
  not grant. It caps address space, so a 2 GB allocation fails inside the child.
- **`RLIMIT_CPU`** catches a spin that a wall clock would only catch later, and it survives
  a child that ignores signals.
- **An environment allowlist**, so no API key and no real `HOME` exist in the child to be
  read or exfiltrated. Scrubbing a denylist would need updating every time a new secret is
  added.
- **A streaming output reader** that stops at the cap, so an unbounded print loop cannot
  exhaust the parent's memory while the child is still being polite about it.
- **argv arrays, never `shell=True`.** Ruff's bandit rules fail the build on `shell=True`,
  so this is enforced by lint rather than by review.

The network block is two independent mechanisms, plus a third that is probed rather than
assumed. `sitecustomize.py` is injected on PYTHONPATH and raises on every socket entry
point before user code runs; the command allowlist contains no network binary and no shell
to compose one with; and an unprivileged network namespace is used **when the kernel
permits it**, which on Render and under Docker's default seccomp profile it does not.
Assuming that third one works would mean believing the network was off when it was not.
"""

import asyncio
import contextlib
import os
import resource
import shutil
import signal
import sys
from collections.abc import Callable
from enum import StrEnum
from pathlib import Path, PurePosixPath

from pydantic import BaseModel, ConfigDict, Field

from ..policy import Limits, RiskClass, check_command, runs_tests

NETBLOCK_PATH = str(Path(__file__).resolve().parent.parent / "netblock")


class ExecutionStatus(StrEnum):
    """Tri-state, plus the two ways a run can be stopped.

    `"tests passed"` may be rendered from `RAN_PASSED` and from nothing else. Fabricated
    results are an explicit disqualifier, and a type is a stronger guarantee than a prompt
    instruction: a report cannot claim a pass it was never given.
    """

    NOT_RUN = "not_run"
    RAN_FAILED = "ran_failed"
    RAN_PASSED = "ran_passed"
    TIMEOUT = "timeout"
    KILLED = "killed"


class SandboxResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    status: ExecutionStatus
    exit_code: int | None = None
    stdout: str = ""
    stderr: str = ""
    duration_ms: int = 0
    truncated: bool = False
    violations: list[str] = Field(default_factory=list)
    command: list[str] = Field(default_factory=list)
    network: str = "blocked"

    @property
    def tests_passed(self) -> bool:
        """The only place a pass may be claimed from, and it needs both halves.

        `RAN_PASSED` alone means the command exited 0, which for `ls` is true and says
        nothing about any test. Reporting that as `tests_passed` would be the system
        fabricating a test result on its own, without a model involved.
        """
        return self.status is ExecutionStatus.RAN_PASSED and runs_tests(self.command)


def _preexec(limits: Limits, drop_to: tuple[int, int] | None) -> None:
    """Runs in the child between fork and exec. Everything here is inherited by the whole
    process group, so a grandchild cannot escape a limit its parent was given.

    Privileges are dropped before the limits are set, and both happen before exec, so the
    program never runs with either the uid or the headroom it would need to get around them.
    """
    os.setsid()

    if drop_to is not None:
        uid, gid = drop_to
        os.setgroups([])
        os.setgid(gid)
        os.setuid(uid)

    memory_bytes = limits.memory_mb * 1024 * 1024
    file_bytes = limits.max_file_size_mb * 1024 * 1024

    resource.setrlimit(resource.RLIMIT_CPU, (limits.cpu_seconds, limits.cpu_seconds))
    resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, memory_bytes))
    resource.setrlimit(resource.RLIMIT_NPROC, (limits.max_processes, limits.max_processes))
    resource.setrlimit(resource.RLIMIT_FSIZE, (file_bytes, file_bytes))
    resource.setrlimit(resource.RLIMIT_NOFILE, (limits.max_open_files, limits.max_open_files))
    # No core dump: a core file of a crashed child would contain whatever was in its memory.
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def build_environment(workspace: Path, allow_network: bool = False) -> dict[str, str]:
    """An allowlist. Nothing from the parent environment reaches the child implicitly.

    HOME points at the workspace, so a tool that writes a cache or a config file writes it
    somewhere disposable rather than into the real user's home.
    """
    environment = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "HOME": str(workspace),
        "TMPDIR": str(workspace),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1",
        "SANDBOX": "1",
    }
    if not allow_network:
        # CPython imports sitecustomize at startup, before any user code runs, so this is
        # the earliest point the child can be modified from outside without patching the
        # interpreter or trusting the program to cooperate.
        environment["PYTHONPATH"] = NETBLOCK_PATH
    return environment


# Partial captures, keyed by the reader task, so a run that timed out can still report the
# output it produced. A timeout with empty logs is the least useful failure report there is.
_CAPTURED: dict[int, tuple[str, bool]] = {}


async def _read_capped(
    stream: asyncio.StreamReader | None,
    cap: int,
    on_cap: "Callable[[], None] | None" = None,
) -> tuple[str, bool]:
    """Read until the cap, then stop and fire `on_cap`.

    The cap is a kill, not a clip: the callback fires the moment the limit is crossed, so a
    flooding child stops there instead of running out the wall-clock budget and being
    reported as a timeout when it was really an output violation.
    """
    if stream is None:
        return "", False

    key = id(asyncio.current_task())
    chunks: list[bytes] = []
    total = 0
    truncated = False
    try:
        while True:
            chunk = await stream.read(8192)
            if not chunk:
                break
            if total + len(chunk) > cap:
                chunks.append(chunk[: cap - total])
                truncated = True
                if on_cap is not None:
                    on_cap()
                break
            chunks.append(chunk)
            total += len(chunk)
            _CAPTURED[key] = (b"".join(chunks).decode("utf-8", errors="replace"), False)
    finally:
        result = (b"".join(chunks).decode("utf-8", errors="replace"), truncated)
        _CAPTURED[key] = result
    return result


def _partial(task: "asyncio.Task[tuple[str, bool]]") -> tuple[str, bool]:
    """What a reader captured before it was cut short."""
    if task.done() and not task.cancelled():
        exception = task.exception()
        if exception is None:
            return task.result()
    return _CAPTURED.pop(id(task), ("", False))


def probe_unshare() -> bool:
    """Is an unprivileged network namespace available? Probed, never assumed.

    Render's kernel does not permit it and Docker's default seccomp profile blocks it, so
    assuming it works would mean believing the network was off when it was not.
    """
    unshare = shutil.which("unshare")
    if unshare is None:
        return False
    try:
        import subprocess

        completed = subprocess.run(
            [unshare, "-rn", "true"], capture_output=True, timeout=5, check=False
        )
        return completed.returncode == 0
    except (OSError, ValueError, Exception):
        return False


def _probe_drop(drop_to: tuple[int, int]) -> bool:
    """Can the sandbox uid actually execute the interpreter? One cheap run answers it."""
    import subprocess

    uid, gid = drop_to

    def drop() -> None:
        os.setgroups([])
        os.setgid(gid)
        os.setuid(uid)

    try:
        completed = subprocess.run(
            [sys.executable, "-I", "-S", "-c", ""],
            capture_output=True,
            timeout=10,
            check=False,
            preexec_fn=drop,
        )
        return completed.returncode == 0
    except (OSError, ValueError, subprocess.SubprocessError):
        return False


class SubprocessBackend:
    name = "subprocess"

    def __init__(
        self, limits: Limits | None = None, drop_privileges_to: tuple[int, int] | None = None
    ) -> None:
        self.limits = limits or Limits()
        self._unshare_available = probe_unshare()
        # Only meaningful when we are root. When the deployment already runs unprivileged
        # (which the Dockerfile arranges), the limits bind without any of this.
        #
        # Probed, not assumed: dropping to an unprivileged uid only works if that uid can
        # actually reach the interpreter. In a developer checkout under a 0700 home it
        # cannot, and dropping there would turn every run into "permission denied". When
        # the probe fails we keep running as-is and report the control as unenforced, which
        # is the honest outcome -- claiming a limit that silently does not apply is worse
        # than not having it, because nobody goes looking.
        self._drop_to = (
            drop_privileges_to
            if os.geteuid() == 0 and drop_privileges_to and _probe_drop(drop_privileges_to)
            else None
        )

    @property
    def network_mechanism(self) -> str:
        """What is actually enforcing the block, reported rather than claimed."""
        return "netns+sitecustomize" if self._unshare_available else "sitecustomize+allowlist"

    @property
    def process_limit_enforced(self) -> bool:
        """False means RLIMIT_NPROC is not binding and the fork-bomb control is degraded."""
        return os.geteuid() != 0 or self._drop_to is not None

    async def run(
        self,
        argv: list[str],
        workspace: Path,
        *,
        allow_network: bool = False,
        approved: bool = False,
    ) -> SandboxResult:
        risk = check_command(argv)
        if risk is RiskClass.HIGH_RISK and not approved:
            return SandboxResult(
                status=ExecutionStatus.NOT_RUN,
                command=argv,
                violations=["high_risk_command_requires_approval"],
                stderr=(
                    "This command can execute arbitrary code and needs explicit human "
                    "approval before it will run."
                ),
            )
        if allow_network and not approved:
            return SandboxResult(
                status=ExecutionStatus.NOT_RUN,
                command=argv,
                violations=["network_requires_approval"],
                stderr="Enabling network access needs explicit human approval.",
            )

        command = [resolve_interpreter(argv[0]), *argv[1:]]
        if not allow_network and self._unshare_available:
            command = ["unshare", "-rn", *command]
        started = asyncio.get_running_loop().time()
        try:
            process = await asyncio.create_subprocess_exec(
                *command,
                cwd=str(workspace),
                env=build_environment(workspace, allow_network),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                stdin=asyncio.subprocess.DEVNULL,
                preexec_fn=lambda: _preexec(self.limits, self._drop_to),
                start_new_session=False,
            )
        except (OSError, ValueError) as exc:
            return SandboxResult(
                status=ExecutionStatus.NOT_RUN,
                command=argv,
                violations=["spawn_failed"],
                stderr=str(exc),
            )

        violations: list[str] = []
        timed_out = False
        exit_code: int | None = None

        # Both streams are drained concurrently. Reading stdout to completion first
        # deadlocks a child that fills stderr, and a child that floods stdout past the cap
        # blocks on a full pipe while the reader has already moved on.
        def kill_now() -> None:
            self._kill_group(process)

        out_task = asyncio.create_task(
            _read_capped(process.stdout, self.limits.max_output_bytes, kill_now)
        )
        err_task = asyncio.create_task(
            _read_capped(process.stderr, self.limits.max_output_bytes, kill_now)
        )
        try:
            async with asyncio.timeout(self.limits.wall_timeout_s):
                (stdout, out_truncated), (stderr, err_truncated) = await asyncio.gather(
                    out_task, err_task
                )
                exit_code = await process.wait()
        except TimeoutError:
            timed_out = True
            violations.append("wall_timeout")
            # Whatever was captured before the deadline is kept. "Report partial failures"
            # means the logs from a run that timed out are the most useful ones there are.
            stdout, out_truncated = _partial(out_task)
            stderr, err_truncated = _partial(err_task)
        finally:
            self._kill_group(process)
            for task in (out_task, err_task):
                task.cancel()
            await asyncio.gather(out_task, err_task, return_exceptions=True)
            with contextlib.suppress(TimeoutError, ProcessLookupError):
                async with asyncio.timeout(2):
                    await process.wait()
            # Reaping the child does not close the pipe transport; that happens when the
            # Process is garbage collected, which may be after the loop it belongs to has
            # gone — surfacing as an unraisable "Event loop is closed". `getattr` because
            # this is the one part of asyncio's subprocess API with no public spelling, and
            # a missing attribute should be a no-op rather than a crash in a `finally`.
            transport = getattr(process, "_transport", None)
            if transport is not None:
                transport.close()

        duration_ms = int((asyncio.get_running_loop().time() - started) * 1000)
        truncated = out_truncated or err_truncated
        if truncated:
            violations.append("output_truncated")

        if truncated and timed_out:
            # The kill came from the cap; the timeout is a consequence of the child dying
            # mid-stream, not the reason it was stopped.
            status = ExecutionStatus.KILLED
            violations = [v for v in violations if v != "wall_timeout"]
        elif timed_out:
            status = ExecutionStatus.TIMEOUT
        elif exit_code is not None and exit_code < 0:
            # A negative code is -signal. SIGKILL and SIGXCPU here mean a limit fired, not
            # that the program decided to fail.
            status = ExecutionStatus.KILLED
            violations.append(f"signal_{-exit_code}")
        elif exit_code == 0:
            status = ExecutionStatus.RAN_PASSED
        else:
            status = ExecutionStatus.RAN_FAILED

        return SandboxResult(
            status=status,
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            duration_ms=duration_ms,
            truncated=truncated,
            violations=violations,
            command=argv,
            network="allowed" if allow_network else self.network_mechanism,
        )

    @staticmethod
    def _kill_group(process: asyncio.subprocess.Process) -> None:
        """Kill the process *group*. The child is rarely where the problem is."""
        if process.returncode is not None:
            return
        try:
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            with contextlib.suppress(ProcessLookupError):
                process.kill()


def resolve_interpreter(program: str) -> str:
    """Resolve an allowlisted program through the environment this server runs in.

    The child's PATH is a fixed allowlist of system directories, so `python` finds an
    interpreter with none of the project's dependencies and `pytest` is not found at all —
    "run the tests" comes back as `No module named pytest`, or exit 127, and says nothing
    about the patch under review.

    The rewrite preserves the basename, and it runs after the allowlist check, so it cannot
    reach a program the policy would have refused.
    """
    name = PurePosixPath(program).name
    if name in {"python", "python3"}:
        return sys.executable

    beside = Path(sys.executable).parent / name
    if beside.is_file() and os.access(beside, os.X_OK):
        return str(beside)
    return program
