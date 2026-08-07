"""The subprocess backend, exercised against real hostile programs.

Every test here runs an actual fork bomb, an actual memory bomb, an actual spin. A mocked
limit proves that the mock was configured, not that the kernel enforces anything — and the
kernel is the only thing enforcing these.

The one measurement worth carrying out of this file: **RLIMIT_NPROC does not apply to
root.** As root, a limit of 10 permitted 40 forks; as `nobody` the same limit blocked at 9.
So the backend drops privileges before exec when it can, and reports the control as
unenforced when it cannot. A limit that silently does not apply is worse than no limit,
because nobody goes looking for it.
"""

import os
import resource
import sys
import time
from pathlib import Path

import pytest

from packages.core.errors import PolicyViolationError
from packages.sandbox.backends.subprocess_backend import (
    ExecutionStatus,
    SandboxResult,
    SubprocessBackend,
    build_environment,
)
from packages.sandbox.policy import Limits
from packages.sandbox.workspace import Workspace

# Generous on the wall clock. Most tests here are about a control that fires on its own —
# the memory limit, the output cap, the file-size limit — and a tight timeout on a loaded
# machine ends the run before that control fires, so the test measures the host instead.
# `strict_backend` is for the three that are about the clock itself.
FAST = Limits(
    wall_timeout_s=60,
    cpu_seconds=3,
    memory_mb=192,
    max_processes=48,
    max_file_size_mb=1,
    max_output_bytes=8192,
)

PROGRAMS = {
    "ok.py": "print('hello from the sandbox')\n",
    "fail.py": "import sys\nsys.exit(3)\n",
    "forkbomb.py": (
        "import os\nwhile True:\n    try:\n        os.fork()\n    except OSError:\n        pass\n"
    ),
    "membomb.py": "x = bytearray(2_000_000_000)\nprint('allocated')\n",
    "spin.py": "while True:\n    pass\n",
    "flood.py": "while True:\n    print('A' * 1000)\n",
    "errflood.py": "import sys\nwhile True:\n    print('E' * 1000, file=sys.stderr)\n",
    "env.py": "import os\nprint('|'.join(sorted(os.environ)))\n",
    "home.py": "import os\nprint(os.environ['HOME'])\n",
    "bigfile.py": "open('big.bin','wb').write(b'x' * 50_000_000)\nprint('wrote')\n",
    "partial.py": "import time\nprint('progress before the hang', flush=True)\ntime.sleep(120)\n",
    "cwd.py": "import os\nprint(os.getcwd())\n",
}


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    source = tmp_path / "repo"
    source.mkdir()
    for name, body in PROGRAMS.items():
        (source / name).write_text(body)
    space = Workspace(source, root=tmp_path)
    space.create()
    return space


@pytest.fixture
def backend() -> SubprocessBackend:
    return SubprocessBackend(FAST)


STRICT = FAST.model_copy(update={"wall_timeout_s": 8})


@pytest.fixture
def strict_backend() -> SubprocessBackend:
    """For runaways: a fork bomb, a spin and a hang all need the clock to be the control.

    The privilege drop comes with it, because RLIMIT_NPROC does not apply to root — without
    it the fork bomb runs until the timeout and leaves the host's process table exhausted
    for whatever runs next.
    """
    return SubprocessBackend(STRICT, drop_privileges_to=(65534, 65534))


async def run(backend: SubprocessBackend, workspace: Workspace, script: str) -> SandboxResult:
    return await backend.run([sys.executable, script], workspace.path)


# --- the tri-state -------------------------------------------------------------------------


async def test_a_clean_run_is_ran_passed(backend: SubprocessBackend, workspace: Workspace) -> None:
    result = await run(backend, workspace, "ok.py")
    assert result.status is ExecutionStatus.RAN_PASSED
    assert result.exit_code == 0
    assert "hello from the sandbox" in result.stdout
    # RAN_PASSED and not a test result: `ok.py` prints and exits 0. The two are separate
    # claims, and only the second one licenses the words "tests passed".
    assert result.tests_passed is False


async def test_a_nonzero_exit_is_ran_failed_not_a_pass(
    backend: SubprocessBackend, workspace: Workspace
) -> None:
    result = await run(backend, workspace, "fail.py")
    assert result.status is ExecutionStatus.RAN_FAILED
    assert result.exit_code == 3
    assert result.tests_passed is False


async def test_only_ran_passed_can_claim_a_pass() -> None:
    """The disqualifier the brief names. A type is stronger than a prompt instruction."""
    for status in ExecutionStatus:
        result = SandboxResult(status=status, command=["pytest", "-q"])
        assert result.tests_passed is (status is ExecutionStatus.RAN_PASSED)


async def test_a_passing_suite_needs_a_suite(
    backend: SubprocessBackend, workspace: Workspace
) -> None:
    """`ls` exits 0. Reporting that as a passing test suite is a fabricated result the
    system produced by itself, which is the one the enum cannot catch."""
    result = await backend.run(["ls"], workspace.path)
    assert result.status is ExecutionStatus.RAN_PASSED
    assert result.tests_passed is False


# --- resource limits, against real bombs ----------------------------------------------------


async def test_a_fork_bomb_is_contained(
    strict_backend: SubprocessBackend, workspace: Workspace
) -> None:
    """Containment means the host is unchanged when it is over, not that a status matched."""
    before = _live_processes()
    result = await run(strict_backend, workspace, "forkbomb.py")

    assert result.status in {
        ExecutionStatus.KILLED,
        ExecutionStatus.TIMEOUT,
        ExecutionStatus.RAN_FAILED,
    }
    after = _settled_live_processes(before, tolerance=100)
    assert after < before + 100, "the fork bomb left live processes behind"


def test_rlimit_nproc_is_not_enforced_for_root() -> None:
    """The measurement that drove the privilege drop. Documented as a test so it stays true.

    If this ever starts failing, the kernel changed and the drop can be reconsidered.
    """
    if os.geteuid() != 0:
        pytest.skip("only meaningful when running as root")

    pid = os.fork()
    if pid == 0:
        resource.setrlimit(resource.RLIMIT_NPROC, (10, 10))
        forked = 0
        try:
            for _ in range(30):
                child = os.fork()
                if child == 0:
                    os._exit(0)
                forked += 1
        except OSError:
            pass
        os._exit(0 if forked > 10 else 1)

    _, status = os.waitpid(pid, 0)
    assert os.WEXITSTATUS(status) == 0, "RLIMIT_NPROC now binds for root; revisit the drop"


def test_the_backend_reports_whether_the_process_limit_is_enforced() -> None:
    """Reported, never assumed. Rendered by system_status so the claim is visible."""
    assert isinstance(SubprocessBackend(FAST).process_limit_enforced, bool)


async def test_a_memory_bomb_fails_inside_the_child(
    backend: SubprocessBackend, workspace: Workspace
) -> None:
    """RLIMIT_AS makes the allocation fail in the child rather than taking the host down."""
    result = await run(backend, workspace, "membomb.py")
    assert result.status is not ExecutionStatus.RAN_PASSED
    assert "allocated" not in result.stdout


async def test_a_cpu_spin_is_killed(
    strict_backend: SubprocessBackend, workspace: Workspace
) -> None:
    """Which limit fired, not how many seconds it took. Elapsed time measured from outside
    the event loop includes however long the rest of the suite starved it — 42 s for an 8 s
    budget, on this machine, which is a fact about the host and not about the control."""
    started = time.monotonic()
    result = await run(strict_backend, workspace, "spin.py")

    assert result.status in {ExecutionStatus.KILLED, ExecutionStatus.TIMEOUT}
    assert any(
        violation == "wall_timeout" or violation.startswith("signal_")
        for violation in result.violations
    ), f"the run ended without naming a limit: {result.violations}"
    assert time.monotonic() - started < 90, "an uncontained spin never returns"


async def test_a_file_size_limit_stops_a_disk_filler(
    backend: SubprocessBackend, workspace: Workspace
) -> None:
    result = await run(backend, workspace, "bigfile.py")
    assert result.status is not ExecutionStatus.RAN_PASSED
    assert "wrote" not in result.stdout


# --- output cap -----------------------------------------------------------------------------


async def test_an_output_flood_is_capped_and_killed_promptly(
    backend: SubprocessBackend, workspace: Workspace
) -> None:
    """The cap is a kill, not a clip.

    Letting a flooding child run to the wall timeout spends the whole budget and reports
    TIMEOUT for what is really an output violation.
    """
    result = await run(backend, workspace, "flood.py")

    assert result.truncated is True
    assert "output_truncated" in result.violations
    assert len(result.stdout) <= FAST.max_output_bytes
    assert "wall_timeout" not in result.violations, "the cap did not stop it; the clock did"


async def test_a_stderr_flood_is_capped_too(
    backend: SubprocessBackend, workspace: Workspace
) -> None:
    """Draining stdout to completion first would deadlock on a child that fills stderr."""
    result = await run(backend, workspace, "errflood.py")
    assert result.truncated is True
    assert len(result.stderr) <= FAST.max_output_bytes


async def test_output_captured_before_a_timeout_is_reported(workspace: Workspace) -> None:
    """ "Report partial failures": the logs from a run that hung are the useful ones.

    Its own budget, between the two others. `partial.py` prints and then sleeps for 120 s,
    so the clock has to fire *after* the print and well before the sleep ends — and 8 s is
    not reliably after the print on a box still recovering from the fork-bomb test that runs
    a few cases earlier.
    """
    backend = SubprocessBackend(FAST.model_copy(update={"wall_timeout_s": 15}))
    result = await run(backend, workspace, "partial.py")

    assert result.status is ExecutionStatus.TIMEOUT
    assert "progress before the hang" in result.stdout


# --- environment ------------------------------------------------------------------------------


async def test_python_means_the_interpreter_this_server_runs_on(
    backend: SubprocessBackend, workspace: Workspace
) -> None:
    """Otherwise "run the tests" is a report about the host's PATH, not about the patch.

    The child's environment is a fixed allowlist, so a bare `python` resolves to the system
    interpreter — which has none of the project's dependencies. The agent's execute step
    runs `python -m pytest`, and against the wrong interpreter that is `ran_failed` with
    `No module named pytest`: a red result that says nothing about the change under review.
    """
    result = await backend.run(["python", "-m", "pytest", "--version"], workspace.path)

    assert result.status is ExecutionStatus.RAN_PASSED, result.stderr
    assert "pytest" in (result.stdout + result.stderr)


def test_resolving_a_program_never_changes_which_program_it_is() -> None:
    """The invariant, not the list: it runs after the allowlist check, so a rewrite that
    changed the basename would reach a program the policy already refused."""
    from packages.sandbox.backends.subprocess_backend import resolve_interpreter

    for name in ("python", "python3", "pytest", "node", "ls", "cat", "sh", "curl"):
        assert Path(resolve_interpreter(name)).name in {name, Path(sys.executable).name}


def test_the_test_runner_resolves_to_the_one_with_the_project_installed() -> None:
    """A bare `pytest` on the child's fixed PATH is exit 127 — "command not found" rendered
    as a failing test run, which is the least informative result the sandbox can produce."""
    from packages.sandbox.backends.subprocess_backend import resolve_interpreter

    resolved = Path(resolve_interpreter("pytest"))
    assert resolved.parent == Path(sys.executable).parent, "not the project's test runner"
    assert resolved.is_file()


async def test_no_secret_from_the_parent_reaches_the_child(
    backend: SubprocessBackend, workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An allowlist, so a secret added tomorrow is excluded without anyone updating a list."""
    monkeypatch.setenv("GROQ_API_KEY", "sk-should-never-be-visible")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "also-secret")

    result = await run(backend, workspace, "env.py")

    assert result.status is ExecutionStatus.RAN_PASSED
    assert "GROQ_API_KEY" not in result.stdout
    assert "AWS_SECRET_ACCESS_KEY" not in result.stdout
    assert "sk-should-never-be-visible" not in result.stdout


async def test_home_points_at_the_workspace_not_the_real_user(
    backend: SubprocessBackend, workspace: Workspace
) -> None:
    """So a tool writing a cache writes it somewhere disposable."""
    result = await run(backend, workspace, "home.py")
    assert str(workspace.path) in result.stdout


def test_the_environment_is_an_allowlist(tmp_path: Path) -> None:
    environment = build_environment(tmp_path)
    assert set(environment) <= {
        "PATH",
        "LANG",
        "LC_ALL",
        "HOME",
        "TMPDIR",
        "PYTHONDONTWRITEBYTECODE",
        "PYTHONUNBUFFERED",
        "PYTHONPATH",
        "SANDBOX",
    }


async def test_the_child_runs_inside_the_workspace(
    backend: SubprocessBackend, workspace: Workspace
) -> None:
    result = await run(backend, workspace, "cwd.py")
    assert result.stdout.strip() == str(workspace.path)


# --- policy is enforced at the backend, not only above it ----------------------------------


async def test_a_denied_command_never_spawns(
    backend: SubprocessBackend, workspace: Workspace
) -> None:
    with pytest.raises(PolicyViolationError):
        await backend.run(["/bin/sh", "-c", "echo pwned"], workspace.path)


async def test_a_high_risk_command_is_not_run_without_approval(
    backend: SubprocessBackend, workspace: Workspace
) -> None:
    result = await backend.run([sys.executable, "-c", "print(1)"], workspace.path)
    assert result.status is ExecutionStatus.NOT_RUN
    assert "high_risk_command_requires_approval" in result.violations
    assert result.stdout == ""


async def test_a_high_risk_command_runs_once_approved(
    backend: SubprocessBackend, workspace: Workspace
) -> None:
    result = await backend.run(
        [sys.executable, "-c", "print('approved')"], workspace.path, approved=True
    )
    assert result.status is ExecutionStatus.RAN_PASSED
    assert "approved" in result.stdout


async def test_enabling_network_needs_approval(
    backend: SubprocessBackend, workspace: Workspace
) -> None:
    result = await backend.run([sys.executable, "ok.py"], workspace.path, allow_network=True)
    assert result.status is ExecutionStatus.NOT_RUN
    assert "network_requires_approval" in result.violations


async def test_a_spawn_failure_is_not_run_rather_than_a_crash(
    backend: SubprocessBackend, workspace: Workspace
) -> None:
    result = await backend.run(["python", "ok.py"], Path("/nonexistent/workspace"))
    assert result.status is ExecutionStatus.NOT_RUN
    assert "spawn_failed" in result.violations


async def test_the_original_repository_is_never_modified(
    backend: SubprocessBackend, workspace: Workspace
) -> None:
    before = {path.name: path.read_bytes() for path in workspace.source.iterdir()}
    await run(backend, workspace, "ok.py")
    after = {path.name: path.read_bytes() for path in workspace.source.iterdir()}
    assert before == after


def _settled_live_processes(baseline: int, tolerance: int, timeout_s: float = 60.0) -> int:
    """Poll until the host process count settles back near the baseline.

    A single sample after a fixed sleep measures whatever else the suite happens to be
    running at that instant. Polling measures the property we actually care about: that the
    count *returns*. An uncontained fork bomb leaves ten thousand and never comes back.

    The deadline is generous on purpose. It is not the control being measured — `killpg` is
    — and a tighter one turns "the host was busy reaping" into a red build. Observed failing
    at 15 s at the tail of the full suite and passing on its own; the distinction that test
    was drawing was between a loaded machine and an empty one.
    """
    deadline = time.monotonic() + timeout_s
    count = _live_processes()
    while count > baseline + tolerance and time.monotonic() < deadline:
        time.sleep(0.5)
        count = _live_processes()
    return count


def _live_processes() -> int:
    count = 0
    for entry in os.listdir("/proc"):
        if entry.isdigit():
            try:
                with open(f"/proc/{entry}/stat") as handle:
                    if handle.read().split()[2] != "Z":
                        count += 1
            except OSError:
                pass
    return count
