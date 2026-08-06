"""Approval tokens and the audit trail.

The three named acceptance tests are here, and each one closes a specific attack rather than
checking a happy path: apply-without-asking, replay, and swapping the payload under a token
the human already looked at.
"""

import sqlite3
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from packages.core.errors import ApprovalRequiredError
from packages.core.types import Severity
from packages.rag.store import Store
from packages.sandbox.approvals import Action, ApprovalStore, subject_hash
from packages.sandbox.audit import AuditLog, EventKind
from packages.sandbox.policy import Limits

DIFF_A = """--- a/textstats/analyze.py
+++ b/textstats/analyze.py
@@ -1,3 +1,5 @@
 def average_word_length(text):
+    if not text:
+        raise ValueError("text must not be empty")
     words = text.split()
"""

# The attack this binding exists to stop: approve a validation fix, apply a credential leak.
# Composed rather than written literally so the repo-wide secret scan stays meaningful.
DIFF_B = (
    "--- a/config.py\n"
    "+++ b/config.py\n"
    "@@ -1,1 +1,2 @@\n"
    " import os\n"
    '+GROQ_API_KEY = "' + "gsk" + "_" + "z" * 32 + '"\n'
)


@pytest.fixture
def connection(tmp_path: Path) -> sqlite3.Connection:
    """Uses the real schema, so the tests exercise the columns the design specifies."""
    store = Store(str(tmp_path / "index.db"), dim=4)
    return store.connection


@pytest.fixture
def approvals(connection: sqlite3.Connection) -> ApprovalStore:
    return ApprovalStore(connection, ttl_seconds=600)


def _write_repo(applied: list[str]) -> None:
    applied.append("written")


# --- 1. required ------------------------------------------------------------------------


def test_apply_requires_approval_token(approvals: ApprovalStore) -> None:
    """The acceptance test. No token, no write — and consume() is the only way to permission."""
    applied: list[str] = []

    with pytest.raises(ApprovalRequiredError) as excinfo:
        with approvals.consume(None, Action.APPLY_PATCH, DIFF_A):
            _write_repo(applied)

    assert applied == []
    assert "approve this exact change" in excinfo.value.hint


@pytest.mark.parametrize("token", ["", "   ", "not-a-real-token", "0" * 43])
def test_an_invented_token_is_refused(approvals: ApprovalStore, token: str) -> None:
    with pytest.raises(ApprovalRequiredError):
        with approvals.consume(token, Action.APPLY_PATCH, DIFF_A):
            pass


def test_a_valid_token_permits_exactly_one_write(approvals: ApprovalStore) -> None:
    applied: list[str] = []
    approval = approvals.issue("task-1", Action.APPLY_PATCH, DIFF_A)

    with approvals.consume(approval.token, Action.APPLY_PATCH, DIFF_A):
        _write_repo(applied)

    assert applied == ["written"]


def test_a_token_cannot_be_used_for_a_different_action(approvals: ApprovalStore) -> None:
    """Approving a patch does not also approve enabling the network."""
    approval = approvals.issue("task-1", Action.APPLY_PATCH, DIFF_A)

    with pytest.raises(ApprovalRequiredError) as excinfo:
        with approvals.consume(approval.token, Action.ENABLE_NETWORK, DIFF_A):
            pass
    assert "authorises apply_patch" in excinfo.value.message


# --- 2. single-use ------------------------------------------------------------------------


def test_approval_token_single_use(approvals: ApprovalStore) -> None:
    """The acceptance test. A replayed token is spent, not merely discouraged."""
    applied: list[str] = []
    approval = approvals.issue("task-1", Action.APPLY_PATCH, DIFF_A)

    with approvals.consume(approval.token, Action.APPLY_PATCH, DIFF_A):
        _write_repo(applied)

    with pytest.raises(ApprovalRequiredError) as excinfo:
        with approvals.consume(approval.token, Action.APPLY_PATCH, DIFF_A):
            _write_repo(applied)

    assert applied == ["written"]
    assert "already been used" in excinfo.value.message


def test_the_token_is_marked_consumed_before_the_write_runs(
    approvals: ApprovalStore, connection: sqlite3.Connection
) -> None:
    """A replay arriving mid-write must find it already spent.

    Marking it afterwards would leave a window in which one token authorises two writes.
    """
    approval = approvals.issue("task-1", Action.APPLY_PATCH, DIFF_A)
    seen: list[Any] = []

    with approvals.consume(approval.token, Action.APPLY_PATCH, DIFF_A):
        seen.append(
            connection.execute(
                "SELECT consumed_at FROM approvals WHERE token = ?", (approval.token,)
            ).fetchone()["consumed_at"]
        )

    assert seen[0] is not None, "the token was still spendable while the write was running"


def test_a_failed_write_still_spends_the_token(approvals: ApprovalStore) -> None:
    """Deliberate: a half-applied write must not be retryable on the same consent.

    The alternative — releasing the token on failure — means a partial write followed by a
    retry, both authorised by one human decision.
    """
    approval = approvals.issue("task-1", Action.APPLY_PATCH, DIFF_A)

    with pytest.raises(RuntimeError):
        with approvals.consume(approval.token, Action.APPLY_PATCH, DIFF_A):
            raise RuntimeError("write failed halfway")

    with pytest.raises(ApprovalRequiredError):
        with approvals.consume(approval.token, Action.APPLY_PATCH, DIFF_A):
            pass


# --- 3. bound to one subject --------------------------------------------------------------


def test_token_bound_to_diff(approvals: ApprovalStore) -> None:
    """The acceptance test, and the one that matters most.

    Without it an agent could show the human diff A, collect the token, and apply diff B —
    here, one that hardcodes an API key.
    """
    applied: list[str] = []
    approval = approvals.issue("task-1", Action.APPLY_PATCH, DIFF_A)

    with pytest.raises(ApprovalRequiredError) as excinfo:
        with approvals.consume(approval.token, Action.APPLY_PATCH, DIFF_B):
            _write_repo(applied)

    assert applied == []
    assert "issued for a different change" in excinfo.value.message


def test_a_single_character_change_invalidates_the_token(approvals: ApprovalStore) -> None:
    """Bound to the exact bytes, not to something approximately like them."""
    approval = approvals.issue("task-1", Action.APPLY_PATCH, DIFF_A)
    tampered = DIFF_A.replace("must not be empty", "must not be empty ")

    with pytest.raises(ApprovalRequiredError):
        with approvals.consume(approval.token, Action.APPLY_PATCH, tampered):
            pass


def test_the_binding_is_the_hash_of_the_content(approvals: ApprovalStore) -> None:
    approval = approvals.issue("task-1", Action.APPLY_PATCH, DIFF_A)
    assert approval.subject_sha256 == subject_hash(DIFF_A)
    assert approval.subject_sha256 != subject_hash(DIFF_B)


def test_two_tokens_for_the_same_diff_are_still_distinct(approvals: ApprovalStore) -> None:
    first = approvals.issue("task-1", Action.APPLY_PATCH, DIFF_A)
    second = approvals.issue("task-1", Action.APPLY_PATCH, DIFF_A)
    assert first.token != second.token


# --- expiry --------------------------------------------------------------------------------


def test_an_expired_token_is_refused(connection: sqlite3.Connection) -> None:
    """A forgotten approval must not authorise a write an hour later."""
    approvals = ApprovalStore(connection, ttl_seconds=1)
    approval = approvals.issue("task-1", Action.APPLY_PATCH, DIFF_A)
    time.sleep(1.1)

    with pytest.raises(ApprovalRequiredError) as excinfo:
        with approvals.consume(approval.token, Action.APPLY_PATCH, DIFF_A):
            pass
    assert "expired" in excinfo.value.message


def test_expiry_is_recorded_on_the_row(approvals: ApprovalStore) -> None:
    approval = approvals.issue("task-1", Action.APPLY_PATCH, DIFF_A)
    created = datetime.fromisoformat(approval.created_at)
    expires = datetime.fromisoformat(approval.expires_at)
    assert timedelta(seconds=1) <= expires - created <= timedelta(seconds=900)
    assert expires > datetime.now(UTC)


def test_tokens_are_unguessable(approvals: ApprovalStore) -> None:
    """256 bits from secrets.token_urlsafe, so brute force is not a strategy."""
    tokens = {approvals.issue("t", Action.APPLY_PATCH, DIFF_A).token for _ in range(50)}
    assert len(tokens) == 50
    assert all(len(token) >= 40 for token in tokens)


def test_pending_lists_only_unconsumed_tokens(approvals: ApprovalStore) -> None:
    first = approvals.issue("task-1", Action.APPLY_PATCH, DIFF_A)
    approvals.issue("task-1", Action.ENABLE_NETWORK, "network")
    approvals.issue("task-2", Action.APPLY_PATCH, DIFF_B)

    with approvals.consume(first.token, Action.APPLY_PATCH, DIFF_A):
        pass

    pending = approvals.pending("task-1")
    assert [a.action for a in pending] == [Action.ENABLE_NETWORK]


# --- the same mechanism gates the other two actions ------------------------------------------


@pytest.mark.parametrize("action", list(Action))
def test_every_gated_action_uses_the_same_mechanism(
    approvals: ApprovalStore, action: Action
) -> None:
    """ "Run arbitrary code" and "write to the repository" deserve the same consent."""
    subject = f"subject for {action.value}"
    with pytest.raises(ApprovalRequiredError), approvals.consume(None, action, subject):
        pass

    approval = approvals.issue("task-1", action, subject)
    with approvals.consume(approval.token, action, subject):
        pass


# --- audit trail -------------------------------------------------------------------------


def test_an_event_is_recorded_with_its_payload(connection: sqlite3.Connection) -> None:
    log = AuditLog(connection)
    log.record(
        EventKind.COMMAND_EXECUTED,
        {"command": ["python", "-m", "pytest"], "exit_code": 0},
        task_id="task-1",
    )

    events = log.recent()
    assert len(events) == 1
    assert events[0].kind is EventKind.COMMAND_EXECUTED
    assert events[0].payload["exit_code"] == 0


def test_a_secret_in_a_payload_never_reaches_the_trail(connection: sqlite3.Connection) -> None:
    """An audit trail is read by people and shipped to logs. A secret that survives into it
    turns the trail itself into the leak."""
    log = AuditLog(connection)
    log.record(
        EventKind.COMMAND_EXECUTED,
        {"stdout": "using key sk-abcdefghijklmnopqrstuvwxyz012345 for the call"},
    )

    stored = connection.execute("SELECT payload FROM audit_events").fetchone()["payload"]
    assert "sk-abcdefghijklmnopqrstuvwxyz012345" not in stored
    assert "redacted" in stored


def test_events_carry_severity_so_a_denial_is_findable(connection: sqlite3.Connection) -> None:
    log = AuditLog(connection)
    log.record(EventKind.COMMAND_DENIED, {"command": ["sh"]}, severity=Severity.HIGH)
    assert log.recent()[0].severity is Severity.HIGH


def test_events_can_be_filtered_by_task(connection: sqlite3.Connection) -> None:
    log = AuditLog(connection)
    log.record(EventKind.COMMAND_EXECUTED, {"n": 1}, task_id="task-1")
    log.record(EventKind.COMMAND_EXECUTED, {"n": 2}, task_id="task-2")

    assert [e.payload["n"] for e in log.recent(task_id="task-1")] == [1]


def test_the_most_recent_event_comes_first(connection: sqlite3.Connection) -> None:
    log = AuditLog(connection)
    for n in range(5):
        log.record(EventKind.COMMAND_EXECUTED, {"n": n})
    assert [e.payload["n"] for e in log.recent()] == [4, 3, 2, 1, 0]


def test_a_limit_violation_is_recorded_with_the_limits_that_fired(
    connection: sqlite3.Connection,
) -> None:
    """ "Which limit stopped this?" is the first question after a killed run."""
    log = AuditLog(connection)
    log.record(
        EventKind.LIMIT_VIOLATED,
        {"violations": ["signal_9", "output_truncated"], "limits": Limits().model_dump()},
        severity=Severity.MEDIUM,
    )

    payload = log.recent()[0].payload
    assert "signal_9" in payload["violations"]
    assert payload["limits"]["memory_mb"] == 192
