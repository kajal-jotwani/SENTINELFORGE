"""Request and response bodies.

Requests are `extra="forbid"`, matching the MCP tool contract: a client that sent the wrong
field learns so here rather than getting a result that quietly ignored half its request.

Responses are declared rather than left as `dict[str, Any]` because the web client's types
are generated from the OpenAPI schema, and a schema of `object` generates nothing. They
restate the tool models rather than importing them — `services/api` may not reach into the
server — and `tests/test_api_contract.py` compares the two against the live registry, so the
restatement cannot drift.
"""

import unicodedata
from pathlib import PurePosixPath
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class IngestRequest(Strict):
    filename: str = Field(min_length=1, max_length=255)
    content: str
    collection: Literal["docs", "repo"] = "docs"
    base64_encoded: bool = False

    @field_validator("filename")
    @classmethod
    def _sanitise(cls, value: str) -> str:
        """A filename is a citation label here, never a path.

        Nothing downstream opens it, so this is defence in depth — but a stored
        `../../etc/passwd` renders in a citation as though the corpus contained it, and a
        bidi override renders `‮gnp.exe` as `exe.png` in the same place.
        """
        # Checked before stripping: `strip()` would turn "\n.md" into the valid ".md",
        # which accepts a different filename rather than refusing this one.
        if any(unicodedata.category(character) in {"Cc", "Cf", "Co", "Cn"} for character in value):
            raise ValueError("filename must not contain control or formatting characters")
        cleaned = value.strip()
        if not cleaned or "\\" in cleaned or cleaned != PurePosixPath(cleaned).name:
            raise ValueError("filename must be a bare name, with no path separators")
        if cleaned in {".", ".."}:
            raise ValueError("filename must not be a path segment")
        return cleaned


class AskRequest(Strict):
    question: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=6, gt=0, le=20)
    collection: Literal["docs", "repo"] | None = None


class TaskRequest(Strict):
    prompt: str = Field(min_length=1, max_length=2000)
    target_files: list[str] = Field(default_factory=list, max_length=20)


class ApproveRequest(Strict):
    patch_id: str = Field(min_length=1, max_length=128)


class SandboxRequest(Strict):
    command: list[str] = Field(min_length=1, max_length=32)
    patch_id: str | None = Field(default=None, max_length=128)


# --- responses ----------------------------------------------------------------------------


class Health(BaseModel):
    status: Literal["ok", "degraded"]
    mcp_connected: bool
    tools: list[str]
    detail: str | None
    version: str


class ToolSummary(BaseModel):
    name: str
    description: str


class IndexStats(BaseModel):
    documents: int
    chunks: int
    embedded_chunks: int
    quarantined_documents: int


class SandboxStatus(BaseModel):
    backend: str
    network: str
    process_limit_enforced: bool
    wall_timeout_s: int
    memory_mb: int
    max_processes: int


class Document(BaseModel):
    doc_id: str
    filename: str
    collection: str
    media_type: str
    byte_size: int
    chunks: int
    ingested_at: str
    injection_severity: str


class ErrorBody(BaseModel):
    code: str
    message: str
    hint: str
    retryable: bool


class System(BaseModel):
    """The System screen. Every field below the first two may be missing when the boundary
    cannot answer — which is the case this screen exists to show."""

    mcp_connected: bool
    tools: list[ToolSummary]
    status_error: ErrorBody | None = None
    version: str | None = None
    mode: str | None = None
    provider: str | None = None
    model: str | None = None
    data_processing: Literal["local", "external"] | None = None
    offline: bool | None = None
    embedding_backend: str | None = None
    embedding_dimensions: int | None = None
    index: IndexStats | None = None
    sandbox: SandboxStatus | None = None
    capabilities: list[str] = Field(default_factory=list)
    documents: list[Document] = Field(default_factory=list)


class DocumentList(BaseModel):
    documents: list[Document]
    totals: IndexStats | None


class InjectionSummary(BaseModel):
    severity: str
    quarantined_chunks: int


class Ingested(BaseModel):
    doc_id: str
    filename: str
    collection: str
    chunks_added: int
    chunks_deduped: int
    skipped_unchanged: bool
    injection: InjectionSummary


class Deleted(BaseModel):
    doc_id: str
    deleted: bool
    orphan_chunks_removed: int


class Citation(BaseModel):
    chunk_id: str
    text: str
    citation: str
    filename: str
    score: float
    injection_severity: str
    quarantined: bool


class Answer(BaseModel):
    question: str
    citations: list[Citation]
    quarantined_count: int
    notice: str | None
    # The withheld filenames, as data. They used to be interpolated into `notice`, which the
    # model reads as the server speaking — so a quarantined document's own heading reached the
    # prompt through the sentence announcing that it had been blocked.
    quarantined_sources: list[str] = Field(default_factory=list)


class PlanStep(BaseModel):
    tool: str
    why: str


class Plan(BaseModel):
    summary: str
    steps: list[PlanStep]


class Evidence(BaseModel):
    chunk_id: str
    citation: str
    text: str


class StepRecord(BaseModel):
    ordinal: int
    step: str
    status: str
    summary: str
    payload: dict[str, Any]
    duration_ms: int


class TaskReport(BaseModel):
    """No defaults: this is always built from a complete `run_task` payload, and a default
    would make every list optional in the generated client for no reason."""

    task_id: str
    prompt: str
    status: str
    plan: Plan | None
    evidence: list[Evidence]
    quarantined_sources: list[str]
    patch_id: str | None
    unified_diff: str | None
    execution_status: str
    tests_passed: bool
    execution_summary: str
    risk_notes: list[str]
    critique: str
    steps: list[StepRecord]
    awaiting_approval: bool


class TaskAccepted(BaseModel):
    task_id: str
    status: Literal["running"]


class Step(BaseModel):
    """One entry in the live timeline, as it arrives over MCP progress notifications."""

    ordinal: int
    total: int
    step: str
    summary: str


class TaskState(BaseModel):
    """The same shape running, finished or failed, so a client polling this never branches
    on a status code to find out which fields exist."""

    task_id: str
    status: Literal["running", "done", "failed"]
    steps: list[Step]
    report: TaskReport | None
    error: ErrorBody | None


class Rejected(BaseModel):
    task_id: str
    status: Literal["rejected"]


class Applied(BaseModel):
    applied: bool
    patch_id: str
    files_written: list[str]


class Limits(BaseModel):
    wall_timeout_s: int
    cpu_seconds: int
    memory_mb: int
    max_processes: int
    max_output_bytes: int


class SandboxRun(BaseModel):
    status: str
    exit_code: int | None
    stdout: str
    stderr: str
    duration_ms: int
    truncated: bool
    violations: list[str]
    limits: Limits
    network: str
    tests_passed: bool


class AuditEvent(BaseModel):
    event_id: str
    ts: str
    request_id: str | None
    task_id: str | None
    kind: str
    severity: str
    payload: dict[str, Any]


class AuditTrail(BaseModel):
    events: list[AuditEvent]
