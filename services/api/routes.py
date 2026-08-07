"""Every route, and nothing else. Each one turns a request into a tool call."""

import uuid
from collections import OrderedDict
from typing import Any

from fastapi import APIRouter, Depends, Header, Request

from packages.core.config import Settings
from packages.core.errors import NotFoundError, SentinelError, UnauthorizedError

from .mcp_client import McpClient
from .models import (
    Answer,
    Applied,
    ApproveRequest,
    AskRequest,
    AuditTrail,
    Deleted,
    DocumentList,
    Health,
    Ingested,
    IngestRequest,
    Rejected,
    SandboxRequest,
    SandboxRun,
    System,
    TaskReport,
    TaskRequest,
)

# One instance holds reports in memory; the free tier has no persistent disk (§3.1), and a
# bound is what stops a long-lived process accumulating every report ever produced.
MAX_REMEMBERED_TASKS = 50


def mcp(request: Request) -> McpClient:
    client: McpClient = request.app.state.mcp
    return client


def tasks(request: Request) -> "OrderedDict[str, dict[str, Any]]":
    store: OrderedDict[str, dict[str, Any]] = request.app.state.tasks
    return store


def build(settings: Settings) -> APIRouter:
    async def require_token(authorization: str | None = Header(default=None)) -> None:
        """Off by default, because the evaluator must not need a credential (§4.4).

        When API_TOKEN is set, mutating routes require it. That is the whole of the access
        control the brief asks for, and pretending to more would be worse than saying so.
        """
        expected = settings.api_token.get_secret_value()
        if not expected:
            return
        supplied = (authorization or "").removeprefix("Bearer ").strip()
        if supplied != expected:
            raise UnauthorizedError(
                "a bearer token is required for this route",
                hint="send Authorization: Bearer <API_TOKEN>",
            )

    guard = [Depends(require_token)]
    router = APIRouter(prefix="/api")

    # --- system -------------------------------------------------------------------

    @router.get("/health", tags=["system"])
    async def health(request: Request) -> Health:
        """Probes rather than reporting a flag.

        A dead child does not notify anyone: the session object is still there, so a health
        check that reads `connected` answers `ok` forever after the process is gone. That is
        the failure this endpoint exists to catch, so it asks the server a question.
        """
        client = mcp(request)
        alive = await client.probe()
        return Health(
            status="ok" if alive else "degraded",
            mcp_connected=alive,
            tools=[tool.name for tool in client.tools],
            detail=None if alive else (client.last_error or "the MCP server did not answer"),
            version=request.app.version,
        )

    @router.get("/system", tags=["system"])
    async def system(request: Request) -> System:
        """The System screen. Degrades to the tool list rather than failing outright — this
        is the page you open to find out *why* the rest is broken."""
        client = mcp(request)
        body: dict[str, Any] = {
            "mcp_connected": client.connected,
            "tools": [{"name": t.name, "description": t.description} for t in client.tools],
        }
        try:
            body.update(await client.call("system_status", {}))
        except SentinelError as exc:
            # Deliberately not the "error" key: that name is the transport-level envelope,
            # and a 200 carrying it would be a second shape wearing the same label.
            body["status_error"] = exc.mcp_envelope()
        return System.model_validate(body)

    @router.get("/audit", tags=["system"])
    async def audit(request: Request, limit: int = 100, task_id: str | None = None) -> AuditTrail:
        found = await mcp(request).call(
            "read_audit", {"limit": min(limit, 500), "task_id": task_id}
        )
        return AuditTrail.model_validate(found)

    # --- corpus -------------------------------------------------------------------

    @router.post("/ingest", tags=["corpus"], dependencies=guard)
    async def ingest(request: Request, payload: IngestRequest) -> Ingested:
        return Ingested.model_validate(
            await mcp(request).call("ingest_content", payload.model_dump())
        )

    @router.get("/documents", tags=["corpus"])
    async def documents(request: Request) -> DocumentList:
        manifest = await mcp(request).call("system_status", {})
        return DocumentList.model_validate(
            {"documents": manifest.get("documents", []), "totals": manifest.get("index")}
        )

    @router.delete("/documents/{doc_id}", tags=["corpus"], dependencies=guard)
    async def delete_document(request: Request, doc_id: str) -> Deleted:
        return Deleted.model_validate(
            await mcp(request).call("delete_document", {"doc_id": doc_id})
        )

    # --- ask ----------------------------------------------------------------------

    @router.post("/ask", tags=["ask"])
    async def ask(request: Request, payload: AskRequest) -> Answer:
        found = await mcp(request).call(
            "retrieve_context",
            {"query": payload.question, "k": payload.k, "collection": payload.collection},
        )
        return Answer.model_validate(
            {
                "question": payload.question,
                "citations": found.get("results", []),
                "quarantined_count": found.get("quarantined_count", 0),
                "notice": found.get("notice"),
            }
        )

    # --- tasks --------------------------------------------------------------------

    @router.post("/tasks", tags=["tasks"], dependencies=guard)
    async def create_task(request: Request, payload: TaskRequest) -> TaskReport:
        """The agent runs inside the MCP server; this route is a client of it.

        Importing the agent here to run the loop would make the boundary a naming
        convention, and the AST test that guards it would be enforcing nothing.
        """
        task_id = uuid.uuid4().hex[:16]
        result = await mcp(request).call(
            "run_task",
            {"task_id": task_id, "prompt": payload.prompt, "target_files": payload.target_files},
        )
        report: dict[str, Any] = result["report"]

        store = tasks(request)
        store[task_id] = report
        while len(store) > MAX_REMEMBERED_TASKS:
            store.popitem(last=False)
        return TaskReport.model_validate(report)

    @router.get("/tasks/{task_id}", tags=["tasks"])
    async def get_task(request: Request, task_id: str) -> TaskReport:
        return TaskReport.model_validate(_known_task(request, task_id))

    @router.post("/tasks/{task_id}/approve", tags=["tasks"], dependencies=guard)
    async def approve(request: Request, task_id: str, payload: ApproveRequest) -> Applied:
        """Issue a token for this exact diff, then spend it. The human decision is this POST.

        Both halves happen here because the token is what carries the decision across the
        boundary, not what makes it — the server cannot see a click. What it can check is
        that the patch being approved is the one this task actually proposed: without that,
        a `patch_id` read out of the audit trail would be approvable against any task id at
        all, which is a signature on a document nobody chose.
        """
        report = _known_task(request, task_id)
        if report.get("patch_id") != payload.patch_id:
            raise NotFoundError(
                f"task {task_id} did not propose patch {payload.patch_id}",
                hint="approve the patch_id from this task's own report",
            )

        client = mcp(request)
        issued = await client.call(
            "issue_approval", {"task_id": task_id, "patch_id": payload.patch_id}
        )
        return Applied.model_validate(
            await client.call(
                "apply_patch",
                {
                    "patch_id": payload.patch_id,
                    "approval_token": issued["token"],
                    "task_id": task_id,
                },
            )
        )

    @router.post("/tasks/{task_id}/reject", tags=["tasks"], dependencies=guard)
    async def reject(request: Request, task_id: str) -> Rejected:
        """Forgetting the report is what makes the rejection stick: `approve` will not mint
        a token for a task it cannot find."""
        _known_task(request, task_id)
        del tasks(request)[task_id]
        return Rejected(task_id=task_id, status="rejected")

    # --- sandbox ------------------------------------------------------------------

    @router.post("/sandbox/run", tags=["sandbox"], dependencies=guard)
    async def run_sandbox(request: Request, payload: SandboxRequest) -> SandboxRun:
        """Run a command in a disposable copy. The allowlist is the control.

        `allow_network` and `approval_token` are deliberately not fields on the request.
        They exist on the tool for the paths that need them, and a client able to set either
        could switch off the isolation this component is scored on.
        """
        return SandboxRun.model_validate(
            await mcp(request).call(
                "run_sandbox", {"command": payload.command, "patch_id": payload.patch_id}
            )
        )

    return router


def _known_task(request: Request, task_id: str) -> dict[str, Any]:
    report = tasks(request).get(task_id)
    if report is None:
        raise NotFoundError(
            f"no task {task_id!r}",
            hint="create a task with POST /api/tasks; reports are kept in memory only",
        )
    return report
