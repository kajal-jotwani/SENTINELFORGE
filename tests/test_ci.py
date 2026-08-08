"""The CI workflow, against the acceptance criterion it was written to meet.

#32: "no step exists in CI that a developer cannot run locally with one command". A workflow
that drifts from `make check` turns a red build into an argument about the runner, so the
commands are compared rather than trusted to stay in step.
"""

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKFLOW = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text())
MAKEFILE = (REPO_ROOT / "Makefile").read_text()

JOBS = WORKFLOW["jobs"]


def steps_of(job: str) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = list(JOBS[job]["steps"])
    return steps


def run_commands(job: str) -> list[str]:
    return [str(step["run"]) for step in steps_of(job) if "run" in step]


def make_targets() -> set[str]:
    return set(re.findall(r"^([a-z][a-z-]*):", MAKEFILE, re.M))


# --- the acceptance criterion ------------------------------------------------------------


def test_every_make_invocation_in_ci_is_a_real_target() -> None:
    """A workflow calling `make lint` after someone renamed the target is a red build that
    says nothing about the code."""
    invoked = {
        target
        for job in JOBS
        for command in run_commands(job)
        for target in re.findall(r"\bmake ([a-z][a-z-]*)", command)
    }
    assert invoked, "the workflow no longer runs make at all"

    unknown = invoked - make_targets()
    assert not unknown, f"CI calls targets the Makefile does not define: {sorted(unknown)}"


def test_ci_runs_every_gate_that_make_check_runs() -> None:
    """`make check` is the contract. A gate CI skips is a gate that is not enforced."""
    check = re.search(r"^check:(.*)$", MAKEFILE, re.M)
    assert check, "the Makefile no longer defines `check`"
    required = set(check.group(1).split())

    covered = {
        target
        for job in JOBS
        for command in run_commands(job)
        for target in re.findall(r"\bmake ([a-z][a-z-]*)", command)
    }
    # `eval` has its own job, because scoring against real weights needs the network.
    covered |= {"eval"} if any("eval.runner" in c for c in run_commands("eval")) else set()

    missing = required - covered
    assert not missing, f"`make check` runs gates CI does not: {sorted(missing)}"


def test_no_step_does_something_a_developer_cannot() -> None:
    """The criterion, stated the other way round. The two jobs that genuinely cannot run in
    `make check` are the ones needing a Docker daemon and the network — and both are named
    here so adding a third is a deliberate edit."""
    beyond_make_check = {"eval", "secrets", "image"}
    assert set(JOBS) - {"check"} == beyond_make_check


# --- the gates that only CI can enforce ---------------------------------------------------


def test_the_eval_job_refuses_to_skip() -> None:
    """Locally a missing model is an environment problem and exits 0. Here it must not:
    that flag is the difference between a gate and a decoration."""
    assert any("--require-model" in command for command in run_commands("eval"))
    assert any("potion-base-8M" in command for command in run_commands("eval"))


def test_the_image_job_runs_the_image_rather_than_only_building_it() -> None:
    """A build proves the Dockerfile parses. It says nothing about whether the service
    inside starts, finds the weights it baked, or spawns its MCP child."""
    commands = " ".join(run_commands("image"))
    assert "docker run" in commands
    assert "/api/health" in commands and '"status":"ok"' in commands
    assert "/api/ask" in commands, "a cold image that answers nothing would pass"
    assert "/api/sandbox/run" in commands, "the image has to carry pytest"


def test_the_image_job_measures_the_memory_budget() -> None:
    """§12.4 gives 512 MB. An image that only builds can still be too big to run."""
    commands = " ".join(run_commands("image"))
    assert "docker stats" in commands
    assert "512" in commands


def test_ci_asserts_the_runner_is_unprivileged() -> None:
    """RLIMIT_NPROC does not apply to root, so a root runner would run the fork-bomb test and
    prove nothing. Checked rather than assumed."""
    assert any("id -u" in command for command in run_commands("check"))


def test_the_secret_scan_covers_history_as_well_as_the_working_tree() -> None:
    """The repo's own scan reads tracked files. A credential committed and then removed is
    still in the history, and that is the one you cannot fix by deleting a line."""
    job = steps_of("secrets")
    assert any("gitleaks" in str(step.get("uses", "")) for step in job)
    assert any(step.get("with", {}).get("fetch-depth") == 0 for step in job)
    assert any("test_repo_structure" in command for command in run_commands("secrets"))


# --- shape ---------------------------------------------------------------------------------


@pytest.mark.parametrize("job", list(JOBS))
def test_every_job_is_bounded(job: str) -> None:
    """A hung job holds a runner until GitHub's six-hour default gives up."""
    assert JOBS[job]["timeout-minutes"] <= 30


def test_the_workflow_runs_on_pull_requests() -> None:
    """Green after merge is a report; green before merge is a gate."""
    triggers = WORKFLOW[True] if True in WORKFLOW else WORKFLOW["on"]
    assert "pull_request" in triggers
    assert triggers["push"]["branches"] == ["main"]


def test_the_python_version_matches_the_project() -> None:
    """3.12 is pinned because several dependencies have no 3.14 wheels."""
    import tomllib

    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    assert pyproject["project"]["requires-python"] == "==3.12.*"
    assert any("uv python install 3.12" in command for job in JOBS for command in run_commands(job))
