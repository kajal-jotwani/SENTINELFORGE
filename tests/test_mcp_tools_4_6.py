"""Tools 4-6: the write path and the gate that makes it safe.

The acceptance criterion is a negative: **no code path reaches a real-repository write
without a valid, unconsumed, diff-bound token.** So the tests attack the write path rather
than exercising it — every way I could think of to get a byte into the real repository
without consent, and the assertion each time is that the repository is byte-identical
afterwards.
"""

import json
import sqlite3
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from packages.agent.patching import build
from packages.core.errors import (
    ApprovalRequiredError,
    InvalidInputError,
    NotFoundError,
    SentinelError,
)
from packages.mcp_server import context as context_module
from packages.mcp_server.registry import invoke
from packages.rag.store import Store
from packages.sandbox.approvals import Action, ApprovalStore
from packages.sandbox.policy import Limits
from packages.sandbox.service import SandboxService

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

TEST_FILE = """from textstats.analyze import average_word_length


def test_rejects_empty():
    try:
        average_word_length("")
    except ValueError:
        return
    raise AssertionError("expected ValueError")
"""

LIMITS = Limits(wall_timeout_s=15, cpu_seconds=8, memory_mb=256, max_output_bytes=32768)


class FakeContext:
    def __init__(self, repo: Path, connection: sqlite3.Connection, tmp: Path) -> None:
        self._repo = repo
        self.store = None
        self.sandbox = SandboxService(repo, connection, limits=LIMITS, workspace_root=tmp)

    @property
    def repo_root(self) -> Path:
        return self._repo


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    source = tmp_path / "repo"
    (source / "textstats").mkdir(parents=True)
    (source / "textstats" / "__init__.py").write_text("")
    (source / "textstats" / "analyze.py").write_text(ORIGINAL)
    (source / "tests").mkdir()
    (source / "tests" / "test_analyze.py").write_text(TEST_FILE)
    return source


@pytest.fixture
def ctx(repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeContext]:
    store = Store(str(tmp_path / "index.db"), dim=4)
    fake = FakeContext(repo, store.connection, tmp_path)
    monkeypatch.setattr(context_module, "get_context", lambda: fake)
    yield fake
    store.close()


def snapshot(repo: Path) -> dict[Path, bytes]:
    return {p.relative_to(repo): p.read_bytes() for p in repo.rglob("*") if p.is_file()}


# --- 4. propose_patch -------------------------------------------------------------------


async def test_propose_returns_the_documented_shape(ctx: FakeContext) -> None:
    result = await invoke(
        "propose_patch",
        {
            "task": "reject empty input",
            "unified_diff": build("textstats/analyze.py", ORIGINAL, FIXED),
            "rationale": "the handbook requires ValueError on empty input",
        },
    )
    assert set(result) == {
        "patch_id",
        "unified_diff",
        "rationale",
        "risk_notes",
        "touched_files",
    }
    assert result["touched_files"] == ["textstats/analyze.py"]
    assert len(result["patch_id"]) == 64


async def test_proposing_writes_nothing(ctx: FakeContext, repo: Path) -> None:
    before = snapshot(repo)
    await invoke(
        "propose_patch",
        {"task": "t", "unified_diff": build("textstats/analyze.py", ORIGINAL, FIXED)},
    )
    assert snapshot(repo) == before


async def test_the_patch_id_is_the_hash_of_the_diff(ctx: FakeContext) -> None:
    """Which is what the approval binds to, so review and apply cannot diverge."""
    from packages.agent.patching import patch_id

    diff = build("textstats/analyze.py", ORIGINAL, FIXED)
    result = await invoke("propose_patch", {"task": "t", "unified_diff": diff})
    assert result["patch_id"] == patch_id(diff)


async def test_a_diff_escaping_the_repository_is_refused(ctx: FakeContext) -> None:
    escape = "--- a/x.py\n+++ b/../../etc/passwd\n@@ -1,1 +1,1 @@\n-a\n+b\n"
    with pytest.raises(InvalidInputError):
        await invoke("propose_patch", {"task": "t", "unified_diff": escape})


async def test_a_diff_touching_an_undeclared_file_is_refused(ctx: FakeContext) -> None:
    diff = build("textstats/analyze.py", ORIGINAL, FIXED) + build(
        "textstats/__init__.py", "", "import os\n"
    )
    with pytest.raises(InvalidInputError) as excinfo:
        await invoke(
            "propose_patch",
            {
                "task": "t",
                "unified_diff": diff,
                "target_files": ["textstats/analyze.py"],
            },
        )
    assert "__init__.py" in excinfo.value.message


async def test_risk_notes_flag_a_credential_in_the_diff(ctx: FakeContext) -> None:
    """A reviewer should be told, not left to spot it."""
    leak = FIXED + '\nAPI_KEY = "' + "gsk" + "_" + "y" * 32 + '"\n'
    result = await invoke(
        "propose_patch",
        {"task": "t", "unified_diff": build("textstats/analyze.py", ORIGINAL, leak)},
    )
    assert any("credential" in note for note in result["risk_notes"])


async def test_risk_notes_flag_a_change_to_a_test_file(ctx: FakeContext) -> None:
    """Changing the test changes what is being proven."""
    result = await invoke(
        "propose_patch",
        {
            "task": "t",
            "unified_diff": build("tests/test_analyze.py", TEST_FILE, TEST_FILE + "\n# noop\n"),
        },
    )
    assert any("what is being proven" in note for note in result["risk_notes"])


# --- 5. run_sandbox ---------------------------------------------------------------------


async def test_running_a_patch_uses_a_copy_and_leaves_the_repository_alone(
    ctx: FakeContext, repo: Path
) -> None:
    """The separation that makes this workflow useful: test first, approve after."""
    before = snapshot(repo)
    proposal = await invoke(
        "propose_patch",
        {"task": "t", "unified_diff": build("textstats/analyze.py", ORIGINAL, FIXED)},
    )

    result = await invoke(
        "run_sandbox",
        {"command": [sys.executable, "-m", "pytest", "-q"], "patch_id": proposal["patch_id"]},
    )

    assert result["status"] == "ran_passed"
    assert result["tests_passed"] is True
    assert snapshot(repo) == before, "running a patch modified the real repository"


async def test_the_unpatched_repository_fails_the_same_test(ctx: FakeContext) -> None:
    """Proves the patch is what made it pass, rather than the test being vacuous."""
    result = await invoke("run_sandbox", {"command": [sys.executable, "-m", "pytest", "-q"]})
    assert result["status"] == "ran_failed"
    assert result["tests_passed"] is False


async def test_the_result_reports_the_limits_that_applied(ctx: FakeContext) -> None:
    result = await invoke("run_sandbox", {"command": ["ls"]})
    assert result["status"] == "ran_passed"
    assert result["limits"]["memory_mb"] == LIMITS.memory_mb
    assert result["network"] in {"netns+sitecustomize", "sitecustomize+allowlist"}


async def test_a_high_risk_command_is_not_run_without_approval(ctx: FakeContext) -> None:
    result = await invoke("run_sandbox", {"command": [sys.executable, "-c", "print(1)"]})
    assert result["status"] == "not_run"
    assert result["tests_passed"] is False
    assert "high_risk_command_requires_approval" in result["violations"]


async def test_a_denied_command_is_an_actionable_error(ctx: FakeContext) -> None:
    with pytest.raises(Exception) as excinfo:
        await invoke("run_sandbox", {"command": ["/bin/sh", "-c", "echo pwned"]})
    assert "allowlist" in str(excinfo.value)


async def test_an_unknown_patch_id_is_not_found(ctx: FakeContext) -> None:
    with pytest.raises(NotFoundError):
        await invoke("run_sandbox", {"command": [sys.executable, "-c", "pass"], "patch_id": "nope"})


async def test_stdout_is_redacted_before_it_leaves_the_sandbox(ctx: FakeContext) -> None:
    leaked = "sk-" + "w" * 32
    proposal = await invoke(
        "propose_patch",
        {
            "task": "t",
            "unified_diff": build(
                "textstats/analyze.py", ORIGINAL, ORIGINAL + f"\nprint({leaked!r})\n"
            ),
        },
    )
    result = await invoke(
        "run_sandbox",
        {
            "command": [sys.executable, "-c", "import textstats.analyze"],
            "patch_id": proposal["patch_id"],
        },
    )
    assert leaked not in result["stdout"] + result["stderr"]


# --- 6. apply_patch: the acceptance criterion --------------------------------------------


async def test_apply_without_a_token_is_a_schema_error(ctx: FakeContext, repo: Path) -> None:
    """approval_token is a required field, so the refusal happens before any handler runs."""
    before = snapshot(repo)
    proposal = await invoke(
        "propose_patch",
        {"task": "t", "unified_diff": build("textstats/analyze.py", ORIGINAL, FIXED)},
    )

    with pytest.raises(InvalidInputError):
        await invoke("apply_patch", {"patch_id": proposal["patch_id"]})
    assert snapshot(repo) == before


@pytest.mark.parametrize("token", ["", "   ", "invented-token", "0" * 43])
async def test_apply_with_an_invalid_token_writes_nothing(
    ctx: FakeContext, repo: Path, token: str
) -> None:
    before = snapshot(repo)
    proposal = await invoke(
        "propose_patch",
        {"task": "t", "unified_diff": build("textstats/analyze.py", ORIGINAL, FIXED)},
    )

    with pytest.raises((ApprovalRequiredError, InvalidInputError)):
        await invoke("apply_patch", {"patch_id": proposal["patch_id"], "approval_token": token})
    assert snapshot(repo) == before


async def test_apply_with_a_valid_token_writes_the_reviewed_change(
    ctx: FakeContext, repo: Path
) -> None:
    diff = build("textstats/analyze.py", ORIGINAL, FIXED)
    proposal = await invoke("propose_patch", {"task": "t", "unified_diff": diff})
    approval = ctx.sandbox.approvals.issue("task-1", Action.APPLY_PATCH, diff)

    result = await invoke(
        "apply_patch",
        {"patch_id": proposal["patch_id"], "approval_token": approval.token},
    )

    assert result["applied"] is True
    assert result["files_written"] == ["textstats/analyze.py"]
    assert (repo / "textstats" / "analyze.py").read_text() == FIXED


async def test_a_token_for_a_different_diff_writes_nothing(ctx: FakeContext, repo: Path) -> None:
    """Show the human a validation fix, apply something else. Refused."""
    reviewed = build("textstats/analyze.py", ORIGINAL, FIXED)
    other = build("textstats/__init__.py", "", "import os\n")

    proposal = await invoke("propose_patch", {"task": "t", "unified_diff": other})
    approval = ctx.sandbox.approvals.issue("task-1", Action.APPLY_PATCH, reviewed)
    before = snapshot(repo)

    with pytest.raises(ApprovalRequiredError):
        await invoke(
            "apply_patch",
            {"patch_id": proposal["patch_id"], "approval_token": approval.token},
        )
    assert snapshot(repo) == before


async def test_a_token_cannot_be_replayed(ctx: FakeContext, repo: Path) -> None:
    diff = build("textstats/analyze.py", ORIGINAL, FIXED)
    proposal = await invoke("propose_patch", {"task": "t", "unified_diff": diff})
    approval = ctx.sandbox.approvals.issue("task-1", Action.APPLY_PATCH, diff)

    await invoke(
        "apply_patch", {"patch_id": proposal["patch_id"], "approval_token": approval.token}
    )
    after_first = snapshot(repo)

    with pytest.raises(ApprovalRequiredError):
        await invoke(
            "apply_patch",
            {"patch_id": proposal["patch_id"], "approval_token": approval.token},
        )
    assert snapshot(repo) == after_first


async def test_apply_is_the_only_tool_that_writes_to_the_repository(
    ctx: FakeContext, repo: Path
) -> None:
    """Every other tool, run against the same repository, leaves it byte-identical."""
    before = snapshot(repo)
    diff = build("textstats/analyze.py", ORIGINAL, FIXED)

    proposal = await invoke("propose_patch", {"task": "t", "unified_diff": diff})
    await invoke(
        "run_sandbox",
        {"command": [sys.executable, "-m", "pytest", "-q"], "patch_id": proposal["patch_id"]},
    )
    await invoke("inspect_repository", {"mode": "tree"})

    assert snapshot(repo) == before


async def test_the_full_workflow_in_order(ctx: FakeContext, repo: Path) -> None:
    """propose, run against a copy, approve that exact diff, apply, verify."""
    diff = build("textstats/analyze.py", ORIGINAL, FIXED)

    proposal = await invoke("propose_patch", {"task": "reject empty input", "unified_diff": diff})
    run = await invoke(
        "run_sandbox",
        {"command": [sys.executable, "-m", "pytest", "-q"], "patch_id": proposal["patch_id"]},
    )
    assert run["tests_passed"] is True
    assert (repo / "textstats" / "analyze.py").read_text() == ORIGINAL, "not applied yet"

    approval = ctx.sandbox.approvals.issue("task-1", Action.APPLY_PATCH, diff)
    await invoke(
        "apply_patch", {"patch_id": proposal["patch_id"], "approval_token": approval.token}
    )

    assert (repo / "textstats" / "analyze.py").read_text() == FIXED


async def test_an_approval_store_write_is_audited(ctx: FakeContext) -> None:
    diff = build("textstats/analyze.py", ORIGINAL, FIXED)
    proposal = await invoke("propose_patch", {"task": "t", "unified_diff": diff})
    approval = ctx.sandbox.approvals.issue("task-1", Action.APPLY_PATCH, diff)
    await invoke(
        "apply_patch", {"patch_id": proposal["patch_id"], "approval_token": approval.token}
    )

    kinds = {event.kind.value for event in ctx.sandbox.audit.recent()}
    assert "patch_applied" in kinds
    assert "patch_proposed" in kinds


def test_approval_is_required_by_the_schema_not_only_by_the_handler() -> None:
    """A required field means the refusal is in the advertised contract, not in a branch."""
    from packages.mcp_server.registry import REGISTRY

    schema = REGISTRY["apply_patch"].input_schema()
    assert "approval_token" in schema["required"]


def test_no_other_tool_takes_an_approval_token() -> None:
    """apply_patch is the only tool that writes outside the sandbox, so it is the only one
    that needs consent to do it."""
    from packages.mcp_server.registry import REGISTRY

    for name, spec in REGISTRY.items():
        if name in {"apply_patch", "run_sandbox"}:
            continue
        assert "approval_token" not in spec.input_schema().get("properties", {}), name


def test_the_approval_store_and_the_sandbox_share_one_database(tmp_path: Path) -> None:
    """So the token being spent and the file being written commit or roll back together."""
    store = Store(str(tmp_path / "index.db"), dim=4)
    service = SandboxService(tmp_path, store.connection, limits=LIMITS)
    assert isinstance(service.approvals, ApprovalStore)
    assert service.approvals._conn is store.connection
    store.close()


def test_importing_the_package_registers_every_tool() -> None:
    """The registry is complete on import, not as a side effect of importing the server."""
    from packages.mcp_server.registry import REGISTRY

    assert {
        "ingest_content",
        "retrieve_context",
        "inspect_repository",
        "propose_patch",
        "run_sandbox",
        "apply_patch",
    } <= set(REGISTRY)


# --- the write policy, on the side of the boundary where it matters -------------------------


def _diff(path: str, before: str, after: str) -> str:
    return build(path, before, after)


def _new_file(path: str, content: str) -> str:
    """A create-this-file diff, spelled the way git spells one."""
    lines = content.splitlines()
    body = "".join(f"+{line}\n" for line in lines)
    return f"--- /dev/null\n+++ b/{path}\n@@ -0,0 +1,{len(lines)} @@\n{body}"


async def _approve_and_apply(ctx: FakeContext, diff: str, task: str = "t1") -> dict[str, Any]:
    proposal = await invoke("propose_patch", {"task": "t", "unified_diff": diff})
    issued = await invoke("issue_approval", {"task_id": task, "patch_id": proposal["patch_id"]})
    return dict(
        await invoke(
            "apply_patch",
            {
                "patch_id": proposal["patch_id"],
                "approval_token": issued["token"],
                "task_id": task,
            },
        )
    )


@pytest.mark.parametrize(
    "path",
    ["conftest.py", "pytest.ini", ".git/config", ".git/hooks/pre-commit", ".env", "run.sh"],
)
async def test_the_write_policy_applies_to_the_real_repository_too(
    ctx: FakeContext, repo: Path, path: str
) -> None:
    """`Workspace.write` refused all of these and `SandboxService.apply` did not, so the
    policy was enforced on the disposable copy and absent on the repository it exists to
    protect.

    `conftest.py` is the one that matters: pytest imports it, so a `conftest.py` written here
    executes on the host the next time anyone runs the tests — arbitrary host code execution
    reached through an approved patch, which is the isolation half of a named disqualifier.
    Demonstrated end to end before this check existed: a 7,090-byte conftest.py replaced by a
    66-byte one that wrote a file outside the repository when pytest next ran.
    """
    before = snapshot(repo)
    with pytest.raises(SentinelError):
        await _approve_and_apply(ctx, _new_file(path, "import os\n"))
    assert snapshot(repo) == before, f"{path} reached the real repository"


async def test_a_patch_that_claims_to_create_an_existing_file_is_refused(
    ctx: FakeContext, repo: Path
) -> None:
    """`--- /dev/null` says the file does not exist, and the renderer takes it at its word:
    it starts from an empty original, so the result replaces rather than adds.

    The diff a human approves then contains no `-` lines and no context — nothing in it says
    anything is being destroyed. Measured: a 500-line file replaced by a one-line diff
    showing only additions, with `risk_notes: []`. The token was bound to the diff; the diff
    was not true.
    """
    before = snapshot(repo)
    truncating = "--- /dev/null\n+++ b/textstats/analyze.py\n@@ -0,0 +1,1 @@\n+# gone\n"

    with pytest.raises(SentinelError) as excinfo:
        await _approve_and_apply(ctx, truncating)

    assert "already exists" in excinfo.value.message
    assert snapshot(repo) == before, "a /dev/null diff truncated a file that was already there"


async def test_a_patch_that_fails_halfway_leaves_nothing_behind(
    ctx: FakeContext, repo: Path
) -> None:
    """`render` is all-or-nothing and the write loop was not: a target that raised left the
    earlier files on disk, with the token already spent and no audit event."""
    before = snapshot(repo)
    good = _diff("textstats/analyze.py", ORIGINAL, FIXED)
    bad = _new_file("conftest.py", "x = 1\n")  # refused by the write policy

    with pytest.raises(SentinelError):
        await _approve_and_apply(ctx, good + bad)

    assert snapshot(repo) == before, "the first file of a failed patch stayed on disk"


async def test_the_real_repository_write_does_not_follow_a_symlink(
    ctx: FakeContext, repo: Path
) -> None:
    """The workspace refuses this deliberately; the repository write resolved the path first
    and then wrote through the link, so `files_written` and the audit event named the link
    while a different file changed."""
    (repo / "alias.py").symlink_to(repo / "textstats" / "analyze.py")
    target_before = (repo / "textstats" / "analyze.py").read_text()

    with pytest.raises(SentinelError):
        await _approve_and_apply(ctx, _new_file("alias.py", "x = 1\n"))

    assert (repo / "textstats" / "analyze.py").read_text() == target_before


async def test_a_refused_apply_is_in_the_audit_trail(ctx: FakeContext) -> None:
    """A rejected apply left no trace at all, so a token being brute-forced or replayed was
    invisible in the record that exists to show it."""
    diff = _diff("textstats/analyze.py", ORIGINAL, FIXED)
    proposal = await invoke("propose_patch", {"task": "t", "unified_diff": diff})

    with pytest.raises(ApprovalRequiredError):
        await invoke(
            "apply_patch",
            {"patch_id": proposal["patch_id"], "approval_token": "nope", "task_id": "t1"},
        )

    audit = await invoke("read_audit", {"limit": 20})
    assert "approval_refused" in {event["kind"] for event in audit["events"]}


async def test_minting_consent_is_itself_recorded(ctx: FakeContext) -> None:
    """Without it the trail showed a patch proposed and a patch applied with nothing between,
    so a token issued for a diff nobody applied left nothing to notice."""
    diff = _diff("textstats/analyze.py", ORIGINAL, FIXED)
    proposal = await invoke("propose_patch", {"task": "t", "unified_diff": diff})
    await invoke("issue_approval", {"task_id": "t1", "patch_id": proposal["patch_id"]})

    audit = await invoke("read_audit", {"limit": 20, "task_id": "t1"})
    assert "approval_issued" in {event["kind"] for event in audit["events"]}


async def test_a_filename_cannot_delete_its_own_audit_event(ctx: FakeContext, repo: Path) -> None:
    """Redaction ran over the serialised JSON, so a match that swallowed a closing quote made
    the payload unparseable and `json.loads` raised inside `record()`.

    Every attacker-supplied field was therefore a suppression primitive. Measured: a file
    named `token=abcdefghijklmnop.py` was written to the real repository, the client was told
    the apply had failed, and `read_audit` had no record of it at all.
    """
    hostile = "token=abcdefghijklmnop.py"
    applied = await _approve_and_apply(ctx, _new_file(hostile, "x = 1\n"))

    assert applied["applied"] is True
    audit = await invoke("read_audit", {"limit": 20, "task_id": "t1"})
    events = [event for event in audit["events"] if event["kind"] == "patch_applied"]
    assert events, "the write happened and its audit event was swallowed"
    assert "token=" not in json.dumps(events[0]["payload"]), "the filename should be redacted"


async def test_a_token_cannot_be_applied_under_a_different_task(ctx: FakeContext) -> None:
    """`pending(task_id)` implies tokens are task-scoped and `consume` did not check, so a
    token approved under one task applied cleanly under another — the diff binding held, so
    the result was an audit trail naming a task that never approved anything."""
    diff = _diff("textstats/analyze.py", ORIGINAL, FIXED)
    proposal = await invoke("propose_patch", {"task": "t", "unified_diff": diff})
    issued = await invoke("issue_approval", {"task_id": "alice", "patch_id": proposal["patch_id"]})

    with pytest.raises(ApprovalRequiredError, match="belongs to task"):
        await invoke(
            "apply_patch",
            {
                "patch_id": proposal["patch_id"],
                "approval_token": issued["token"],
                "task_id": "mallory",
            },
        )


async def test_a_failed_apply_says_so_in_the_audit_trail(ctx: FakeContext, repo: Path) -> None:
    """The trail's last entry was `patch_proposed`, which reads exactly like a patch nobody
    ever tried to apply — while the token had been spent on the attempt.

    Driven by the repository moving between propose and apply, which is the real reason
    validation runs a second time.
    """
    diff = _diff("textstats/analyze.py", ORIGINAL, FIXED)
    proposal = await invoke("propose_patch", {"task": "t", "unified_diff": diff})
    issued = await invoke("issue_approval", {"task_id": "t1", "patch_id": proposal["patch_id"]})

    (repo / "textstats" / "analyze.py").write_text("something else entirely\n")

    with pytest.raises(SentinelError):
        await invoke(
            "apply_patch",
            {
                "patch_id": proposal["patch_id"],
                "approval_token": issued["token"],
                "task_id": "t1",
            },
        )

    audit = await invoke("read_audit", {"limit": 20, "task_id": "t1"})
    assert "patch_rejected" in {event["kind"] for event in audit["events"]}
