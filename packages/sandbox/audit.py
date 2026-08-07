"""A structured record of everything the sandbox did.

Every sandbox action emits one event, to SQLite and to the JSON log, carrying the request id
that produced it. That is what makes a single id traceable from an HTTP request, through the
MCP boundary, into an execution — which is the only way to answer "what actually ran?" after
the fact rather than by re-deriving it.

Payloads are redacted before they are written. An audit trail is read by people and shipped
to logs; a secret that a sandboxed program printed must not survive into it, or the trail
becomes the leak.
"""

import json
import logging
import sqlite3
import uuid
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict

from packages.core.logging import get_request_id
from packages.core.types import Severity

from .secrets import redact

logger = logging.getLogger("sentinelforge.audit")


class EventKind(StrEnum):
    WORKSPACE_CREATED = "workspace_created"
    COMMAND_EXECUTED = "command_executed"
    COMMAND_DENIED = "command_denied"
    LIMIT_VIOLATED = "limit_violated"
    APPROVAL_ISSUED = "approval_issued"
    APPROVAL_CONSUMED = "approval_consumed"
    APPROVAL_REFUSED = "approval_refused"
    PATCH_PROPOSED = "patch_proposed"
    PATCH_APPLIED = "patch_applied"
    # An apply that got past consent and then failed. Without it the trail's last entry was
    # `patch_proposed`, which reads identically to a patch nobody ever tried to apply — while
    # the token was spent and, before the write became atomic, the repository had changed.
    PATCH_REJECTED = "patch_rejected"
    SECRET_DETECTED = "secret_detected"  # noqa: S105 — an event name, not a credential


class AuditEvent(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    event_id: str
    ts: str
    request_id: str | None
    task_id: str | None
    kind: EventKind
    severity: Severity
    payload: dict[str, Any]


def _redact_values(payload: Any) -> Any:
    """Redact each string in the payload, rather than the JSON text of the whole thing.

    Redacting the serialised blob meant the patterns ran across JSON syntax. The credential
    pattern ends with an optional quote, so a match starting inside a string value swallowed
    its closing quote and the replacement was no longer parseable — `json.loads` raised
    *inside* `record()`, and the event for an action that had already happened was never
    written. Every attacker-supplied field was therefore a suppression primitive: a filename
    of `token=abcdefghijklmnop.py` produced a real write to the repository, an `apply_patch
    failed` reply to the client, and no audit entry at all.

    Walking the structure keeps the redaction where it belongs — on the values — and cannot
    produce a payload that fails to serialise.
    """
    if isinstance(payload, str):
        return redact(payload)
    if isinstance(payload, dict):
        return {str(key): _redact_values(value) for key, value in payload.items()}
    if isinstance(payload, list | tuple):
        return [_redact_values(item) for item in payload]
    if isinstance(payload, bool | int | float) or payload is None:
        return payload
    return redact(str(payload))


class AuditLog:
    def __init__(self, connection: sqlite3.Connection) -> None:
        self._conn = connection

    def record(
        self,
        kind: EventKind,
        payload: dict[str, Any],
        *,
        task_id: str | None = None,
        severity: Severity = Severity.LOW,
    ) -> AuditEvent:
        event = AuditEvent(
            event_id=uuid.uuid4().hex,
            ts=datetime.now(UTC).isoformat(timespec="seconds"),
            request_id=get_request_id(),
            task_id=task_id,
            kind=kind,
            severity=severity,
            # Redacted before storage, not before display: the database and the log are both
            # places a secret would outlive the run that produced it.
            payload=_redact_values(payload),
        )

        self._conn.execute(
            "INSERT INTO audit_events (event_id, ts, request_id, task_id, kind, severity, "
            "payload) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                event.event_id,
                event.ts,
                event.request_id,
                event.task_id,
                event.kind.value,
                event.severity.value,
                json.dumps(event.payload),
            ),
        )
        logger.info(event.kind.value, extra={"audit": event.model_dump(mode="json")})
        return event

    def recent(self, limit: int = 100, task_id: str | None = None) -> list[AuditEvent]:
        if task_id is None:
            rows = self._conn.execute(
                "SELECT * FROM audit_events ORDER BY ts DESC, rowid DESC LIMIT ?", (limit,)
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM audit_events WHERE task_id = ? ORDER BY ts DESC, rowid DESC LIMIT ?",
                (task_id, limit),
            ).fetchall()

        return [
            AuditEvent(
                event_id=str(row["event_id"]),
                ts=str(row["ts"]),
                request_id=row["request_id"],
                task_id=row["task_id"],
                kind=EventKind(str(row["kind"])),
                severity=Severity(str(row["severity"])),
                payload=json.loads(str(row["payload"])),
            )
            for row in rows
        ]
