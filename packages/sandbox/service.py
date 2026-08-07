"""The sandbox facade: propose, run, apply.

The separation that makes the workflow both safe and useful:

- **Running** a patch happens in a disposable copy and needs no approval. It is isolated,
  it is thrown away, and refusing to run it would mean asking a human to approve a change
  nobody has tested yet — consent without evidence.
- **Applying** a patch writes to the real repository and always needs approval, bound to
  the exact diff that was reviewed.

So the human approves a change they have seen *tested*, and the thing they approve is the
thing that gets written.
"""

import sqlite3
import uuid
from contextlib import ExitStack, suppress
from pathlib import Path
from typing import IO

from pydantic import BaseModel, ConfigDict, Field

from packages.core.errors import ApprovalRequiredError, NotFoundError, PolicyViolationError
from packages.core.types import Severity

from .approvals import Action, ApprovalStore
from .audit import AuditLog, EventKind
from .backends.subprocess_backend import ExecutionStatus, SandboxResult, SubprocessBackend
from .policy import Limits, RiskClass, check_writable, classify
from .secrets import redact
from .secrets import scan as scan_secrets
from .workspace import Workspace, open_regular_file, truncate_and_write


class Proposal(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    patch_id: str
    unified_diff: str
    rationale: str
    risk_notes: list[str] = Field(default_factory=list)
    touched_files: list[str] = Field(default_factory=list)


class SandboxService:
    """Owns the repository root, the backend, approvals and the audit trail."""

    def __init__(
        self,
        repo_root: Path,
        connection: sqlite3.Connection,
        *,
        limits: Limits | None = None,
        backend: SubprocessBackend | None = None,
        approval_ttl_s: int = 600,
        workspace_root: Path | None = None,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.limits = limits or Limits()
        self.backend = backend or SubprocessBackend(self.limits)
        self.approvals = ApprovalStore(connection, ttl_seconds=approval_ttl_s)
        self.audit = AuditLog(connection)
        self._workspace_root = workspace_root
        self._proposals: dict[str, Proposal] = {}

    # --- propose ------------------------------------------------------------------

    def propose(self, unified_diff: str, rationale: str, task_id: str | None = None) -> Proposal:
        """Validate a diff against the current repository and record it for later.

        Validation happens here rather than at apply time so a diff that cannot be applied
        truthfully is never shown to a human for approval. Approving something unappliable
        wastes the one decision the whole design is built around.
        """
        from packages.agent.patching import validate

        validated = validate(unified_diff, self._read_repo_file)
        # Also checked here, not only at apply. `apply` is where it has to hold, but a
        # proposal for a path the write policy will refuse would otherwise be shown to a
        # human, approved, and rejected afterwards — asking for consent for something that
        # was never going to happen.
        for path in validated.files:
            check_writable(path)
        risks = self._risk_notes(unified_diff, validated.touched_files)

        proposal = Proposal(
            patch_id=validated.patch_id,
            unified_diff=unified_diff,
            rationale=rationale,
            risk_notes=risks,
            touched_files=list(validated.touched_files),
        )
        self._proposals[proposal.patch_id] = proposal
        self.audit.record(
            EventKind.PATCH_PROPOSED,
            {
                "patch_id": proposal.patch_id,
                "touched_files": proposal.touched_files,
                "risk_notes": proposal.risk_notes,
            },
            task_id=task_id,
            severity=Severity.MEDIUM if risks else Severity.LOW,
        )
        return proposal

    def _risk_notes(self, diff: str, touched: tuple[str, ...]) -> list[str]:
        notes: list[str] = []
        findings = scan_secrets(diff)
        if findings:
            notes.append(
                f"the diff contains {len(findings)} credential-shaped string(s): "
                + ", ".join(sorted({f.label for f in findings}))
            )
        if len(touched) > 3:
            notes.append(f"touches {len(touched)} files, which is a wide change to review")
        for path in touched:
            if path.startswith("tests/") or "/tests/" in path or path.startswith("test_"):
                notes.append(f"{path} is a test file; changing it changes what is being proven")
        return notes

    def get(self, patch_id: str) -> Proposal:
        try:
            return self._proposals[patch_id]
        except KeyError:
            raise NotFoundError(
                f"no proposal with id {patch_id!r}",
                hint="call propose_patch first and use the patch_id it returns",
            ) from None

    # --- run ----------------------------------------------------------------------

    async def run(
        self,
        argv: list[str],
        *,
        patch_id: str | None = None,
        task_id: str | None = None,
        approval_token: str | None = None,
        allow_network: bool = False,
    ) -> SandboxResult:
        """Execute in a disposable copy, optionally with a proposed patch applied.

        No approval is needed for the run itself: the workspace is a copy, it is deleted
        afterwards, and the real repository is never opened for writing. Approval *is*
        needed for the two things that escape that isolation — a command that can execute
        anything, and enabling the network.
        """
        from packages.agent.patching import validate

        risk = classify(argv)
        needs_consent = risk is RiskClass.HIGH_RISK or allow_network
        approved = False

        if needs_consent and approval_token:
            action = Action.ENABLE_NETWORK if allow_network else Action.HIGH_RISK_COMMAND
            with self.approvals.consume(approval_token, action, " ".join(argv)):
                approved = True

        with Workspace(self.repo_root, root=self._workspace_root) as workspace:
            self.audit.record(
                EventKind.WORKSPACE_CREATED,
                {"workspace": str(workspace.path), "patch_id": patch_id},
                task_id=task_id,
            )

            if patch_id is not None:
                proposal = self.get(patch_id)
                validated = validate(proposal.unified_diff, workspace.read)
                for path, content in validated.files.items():
                    workspace.write(path, content)

            result = await self.backend.run(
                argv, workspace.path, allow_network=allow_network, approved=approved
            )

        self._record_run(result, task_id)
        return result.model_copy(
            update={"stdout": redact(result.stdout), "stderr": redact(result.stderr)}
        )

    def _record_run(self, result: SandboxResult, task_id: str | None) -> None:
        kind = (
            EventKind.COMMAND_EXECUTED
            if result.status
            not in {ExecutionStatus.NOT_RUN, ExecutionStatus.KILLED, ExecutionStatus.TIMEOUT}
            else EventKind.LIMIT_VIOLATED
        )
        if result.status is ExecutionStatus.NOT_RUN and result.violations:
            kind = EventKind.COMMAND_DENIED

        self.audit.record(
            kind,
            {
                "command": result.command,
                "status": result.status.value,
                "exit_code": result.exit_code,
                "duration_ms": result.duration_ms,
                "violations": result.violations,
                "truncated": result.truncated,
                "network": result.network,
                "limits": self.limits.model_dump(),
            },
            task_id=task_id,
            severity=Severity.MEDIUM if result.violations else Severity.LOW,
        )

    # --- apply --------------------------------------------------------------------

    def apply(
        self, patch_id: str, approval_token: str | None, task_id: str | None = None
    ) -> list[str]:
        """Write to the real repository. The only such path, and it takes a token.

        The token is consumed inside the same block that performs the write, so a replay
        arriving mid-apply finds it spent. Validation runs again against current content:
        the repository may have moved since the diff was proposed, and a token bound to the
        diff says nothing about the file it is being applied to.
        """
        from packages.agent.patching import validate

        proposal = self.get(patch_id)

        # The consent check is entered on its own, so only *its* failure is recorded as a
        # refusal — a validation error inside the body is a different event. A refused apply
        # left no trace at all before this, so a token being brute-forced, replayed or aimed
        # at the wrong diff was invisible in the trail that exists to show exactly that.
        consent = ExitStack()
        try:
            consent.enter_context(
                self.approvals.consume(
                    approval_token, Action.APPLY_PATCH, proposal.unified_diff, task_id=task_id
                )
            )
        except ApprovalRequiredError as exc:
            self.audit.record(
                EventKind.APPROVAL_REFUSED,
                {"patch_id": patch_id, "reason": exc.message},
                task_id=task_id,
                severity=Severity.HIGH,
            )
            raise

        with consent:
            try:
                validated = validate(proposal.unified_diff, self._read_repo_file)
                self._write_all(validated.files)
            except Exception as exc:
                # Every outcome is recorded, not only the happy one. A failure used to leave
                # a spent token, possibly a half-written repository, and an audit trail whose
                # last entry said `patch_proposed` — indistinguishable from a patch nobody
                # ever tried to apply.
                self.audit.record(
                    EventKind.PATCH_REJECTED,
                    {"patch_id": patch_id, "reason": str(exc), "error": type(exc).__name__},
                    task_id=task_id,
                    severity=Severity.HIGH,
                )
                raise

            self.audit.record(
                EventKind.PATCH_APPLIED,
                {"patch_id": patch_id, "files_written": list(validated.files)},
                task_id=task_id,
                severity=Severity.MEDIUM,
            )
            return sorted(validated.files)

    def _write_all(self, files: dict[str, str]) -> None:
        """Write the whole set, with every detectable failure moved in front of the first byte.

        Three passes, in this order, because each one used to fail after something had already
        been written:

        1. **Policy and containment for every path.** Its absence here was the real hole:
           `Workspace.write` applied `check_writable` and this path did not, so the rule was
           enforced on the disposable copy and gone on the repository it protects —
           `conftest.py` is on the protected list, and one written here is imported by the
           next `pytest` on the host. Run as a pre-pass rather than interleaved, or a refusal
           on the third file leaves the first two created and empty.
        2. **Encode everything.** A string that cannot be encoded would otherwise raise with
           earlier files already rewritten.
        3. **Open every target, then write.** `O_TRUNC` truncates at *open*, so opening and
           writing in one pass emptied every earlier file when a later open failed.

        What this does **not** promise: a write that fails mid-set — a full disk, an I/O
        error — leaves earlier files rewritten and the failing one short. Nothing short of a
        journal fixes that, and the `patch_rejected` audit event says which patch was in
        flight when it happened.
        """
        for path in files:
            check_writable(path)
            self._resolve_repo_path(path)  # containment, before anything is opened

        encoded = {path: content.encode("utf-8") for path, content in files.items()}

        handles: list[tuple[IO[bytes], bytes]] = []
        try:
            for path, data in encoded.items():
                # The *unresolved* path, so O_NOFOLLOW can see a symlink: `_resolve_repo_path`
                # returns where a link points, and writing there rewrote whatever it aimed at
                # while the audit event named the link.
                target = self.repo_root / path
                target.parent.mkdir(parents=True, exist_ok=True)
                handles.append((open_regular_file(target, named=path, inside="repository"), data))

            for handle, data in handles:
                truncate_and_write(handle, data)
        finally:
            for handle, _ in handles:
                # Suppressed: a close() that raises here would replace the exception that
                # actually stopped the apply, and `patch_rejected` would name the wrong cause.
                with suppress(OSError):
                    handle.close()

    # --- repository access ---------------------------------------------------------

    def _resolve_repo_path(self, relative: str) -> Path:
        """Containment for the real repository, with the same rule as the workspace."""
        candidate = Path(relative)
        if candidate.is_absolute() or ".." in candidate.parts:
            raise PolicyViolationError(
                f"path {relative!r} escapes the repository",
                hint="patches may only touch files inside the repository root",
            )
        resolved = (self.repo_root / candidate).resolve()
        if resolved != self.repo_root and self.repo_root not in resolved.parents:
            raise PolicyViolationError(
                f"path {relative!r} resolves outside the repository",
                hint="a symlink points out of the tree; it cannot be written",
            )
        return resolved

    def _read_repo_file(self, relative: str) -> str:
        return self._resolve_repo_path(relative).read_text(encoding="utf-8")

    def new_task_id(self) -> str:
        return uuid.uuid4().hex[:16]
