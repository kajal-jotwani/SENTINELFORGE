"""Human consent, enforced server-side.

"No generated change may be silently applied" is not a rule the agent follows — it is a rule
the agent *cannot break*, because the code path that writes to the real repository takes a
token and there is no other code path.

Three properties, and each one closes a specific attack:

1. **Required.** `consume()` raises without a valid token, and it is the only way to get
   permission. A client that never asks for approval simply cannot cause the action.
2. **Bound to one exact subject.** The token carries `sha256(unified_diff)`. Approving diff
   A grants nothing for diff B, so an agent that re-plans after approval needs fresh
   consent — it cannot swap the payload under a token the human already looked at.
3. **Single-use and expiring.** `consumed_at` is set in the *same transaction* as the write
   it authorises, so a replay races against a database constraint rather than against a
   check. Expiry bounds the window in which a stolen or forgotten token means anything.

The same mechanism gates enabling network access and any command classified `high_risk`,
because "run arbitrary code" and "write to the repository" deserve the same consent.
"""

import hashlib
import secrets
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from enum import StrEnum

from pydantic import BaseModel, ConfigDict

from packages.core.errors import ApprovalRequiredError

DEFAULT_TTL_SECONDS = 600


class Action(StrEnum):
    """What a token may authorise. A closed set, so a token cannot be minted for a verb
    nobody implemented."""

    APPLY_PATCH = "apply_patch"
    ENABLE_NETWORK = "enable_network"
    HIGH_RISK_COMMAND = "high_risk_command"


class Approval(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    token: str
    task_id: str
    action: Action
    subject_sha256: str
    created_at: str
    expires_at: str


def subject_hash(subject: str) -> str:
    """What a token is bound to. For a patch this is the exact unified diff."""
    return hashlib.sha256(subject.encode("utf-8")).hexdigest()


class ApprovalStore:
    def __init__(
        self, connection: sqlite3.Connection, ttl_seconds: int = DEFAULT_TTL_SECONDS
    ) -> None:
        self._conn = connection
        self._ttl = ttl_seconds

    def issue(self, task_id: str, action: Action, subject: str) -> Approval:
        """Mint a token for one exact subject.

        The token is 256 bits from `secrets.token_urlsafe`, so guessing it is not a strategy.
        """
        now = datetime.now(UTC)
        approval = Approval(
            token=secrets.token_urlsafe(32),
            task_id=task_id,
            action=action,
            subject_sha256=subject_hash(subject),
            created_at=now.isoformat(timespec="seconds"),
            expires_at=(now + timedelta(seconds=self._ttl)).isoformat(timespec="seconds"),
        )
        self._conn.execute(
            "INSERT INTO approvals (token, task_id, action, subject_sha256, created_at, "
            "expires_at, consumed_at) VALUES (?, ?, ?, ?, ?, ?, NULL)",
            (
                approval.token,
                approval.task_id,
                approval.action.value,
                approval.subject_sha256,
                approval.created_at,
                approval.expires_at,
            ),
        )
        return approval

    @contextmanager
    def consume(self, token: str | None, action: Action, subject: str) -> Iterator[None]:
        """Authorise one action, inside the transaction that performs it.

        The token is marked consumed *before* the body runs and both are committed together,
        so a replay arriving mid-write finds it already spent. Doing it afterwards would
        leave a window where the same token authorises two writes; doing it in a separate
        transaction would leave a window where the write fails and the token is burned.
        """
        if not token:
            raise ApprovalRequiredError(
                f"{action.value} requires human approval",
                hint="ask the user to approve this exact change, then pass the token it returns",
            )

        row = self._conn.execute(
            "SELECT action, subject_sha256, expires_at, consumed_at FROM approvals WHERE token = ?",
            (token,),
        ).fetchone()

        if row is None:
            raise ApprovalRequiredError(
                "approval token is not recognised",
                hint="request approval again; tokens are single-use and short-lived",
            )
        if row["consumed_at"] is not None:
            raise ApprovalRequiredError(
                "approval token has already been used",
                hint="each approval authorises exactly one action; request a new one",
            )
        if str(row["action"]) != action.value:
            raise ApprovalRequiredError(
                f"approval token authorises {row['action']}, not {action.value}",
                hint="request approval for the action you are actually performing",
            )
        if datetime.fromisoformat(str(row["expires_at"])) <= datetime.now(UTC):
            raise ApprovalRequiredError(
                "approval token has expired",
                hint="approvals are short-lived so a forgotten one cannot be used later",
            )
        if str(row["subject_sha256"]) != subject_hash(subject):
            # The important one. Without it an agent could show the human diff A, collect the
            # token, and apply diff B.
            raise ApprovalRequiredError(
                "approval token was issued for a different change",
                hint=(
                    "the content changed after it was approved; show the user the new "
                    "version and request approval for that"
                ),
            )

        self._conn.execute(
            "UPDATE approvals SET consumed_at = ? WHERE token = ? AND consumed_at IS NULL",
            (datetime.now(UTC).isoformat(timespec="seconds"), token),
        )
        yield

    def pending(self, task_id: str) -> list[Approval]:
        rows = self._conn.execute(
            "SELECT token, task_id, action, subject_sha256, created_at, expires_at "
            "FROM approvals WHERE task_id = ? AND consumed_at IS NULL ORDER BY created_at",
            (task_id,),
        ).fetchall()
        return [
            Approval(
                token=str(row["token"]),
                task_id=str(row["task_id"]),
                action=Action(str(row["action"])),
                subject_sha256=str(row["subject_sha256"]),
                created_at=str(row["created_at"]),
                expires_at=str(row["expires_at"]),
            )
            for row in rows
        ]
