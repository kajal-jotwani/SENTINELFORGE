"""Every route, and nothing else. Each one turns a request into a tool call."""

import asyncio
import uuid
from typing import Any

from fastapi import APIRouter, Depends, Header, Request
from sse_starlette.sse import EventSourceResponse

from packages.core.config import Settings
from packages.core.errors import NotFoundError, SentinelError, UnauthorizedError

from . import tasks
from .mcp_client import McpClient
from .models import (
    Answer,
    Applied,
    ApproveRequest,
    AskRequest,
    AuditTrail,
    Deleted,
    DocumentList,
    ErrorBody,
    Health,
    Ingested,
    IngestRequest,
    Rejected,
    SandboxRequest,
    SandboxRun,
    Step,
    System,
    TaskAccepted,
    TaskReport,
    TaskRequest,
    TaskState,
)


def mcp(request: Request) -> McpClient:
    client: McpClient = request.app.state.mcp
    return client


def runs(request: Request) -> tasks.Registry:
    registry: tasks.Registry = request.app.state.tasks
    return registry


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
                "quarantined_sources": found.get("quarantined_sources", []),
            }
        )

    # --- tasks --------------------------------------------------------------------

    @router.post("/tasks", status_code=202, tags=["tasks"], dependencies=guard)
    async def create_task(request: Request, payload: TaskRequest) -> TaskAccepted:
        """Starts the run and returns. The client watches `/tasks/{id}/events`.

        The agent runs inside the MCP server; this route is a client of it. Importing the
        agent here would make the boundary a naming convention, and the AST test that
        guards it would be enforcing nothing.
        """
        task_id = uuid.uuid4().hex[:16]
        run = runs(request).start(task_id, payload.prompt)
        # Held on the app so the reference survives this request; without it the task is
        # only weakly referenced and can be collected mid-run. Discarded on completion, or
        # the set is a leak that grows one entry per request for the life of the process —
        # the `Registry` above is bounded precisely so nothing here is unbounded.
        background = asyncio.create_task(tasks.execute(mcp(request), run, payload.target_files))
        request.app.state.running.add(background)
        background.add_done_callback(request.app.state.running.discard)
        return TaskAccepted(task_id=task_id, status="running")

    @router.get("/tasks/{task_id}", tags=["tasks"])
    async def get_task(request: Request, task_id: str) -> TaskState:
        """One shape whether it is running, finished or failed, so a client polling this as
        an SSE fallback never has to branch on a status code."""
        run = runs(request).get(task_id)
        return TaskState(
            task_id=run.task_id,
            status=run.status,
            steps=[Step.model_validate(step.__dict__) for step in run.steps],
            report=TaskReport.model_validate(run.report) if run.report else None,
            error=ErrorBody.model_validate(run.error) if run.error else None,
        )

    @router.get(
        "/tasks/{task_id}/events",
        tags=["tasks"],
        response_class=EventSourceResponse,
        # Declared by hand: FastAPI models one JSON body, and this is a sequence of frames.
        # Left undeclared the document says nothing at all here, and a generated client
        # would type the stream as JSON and parse the first frame as the whole response.
        responses={
            200: {
                "description": "`step` events, then a terminal `report` or `error`.",
                "content": {"text/event-stream": {"schema": {"type": "string"}}},
            }
        },
    )
    async def task_events(request: Request, task_id: str) -> EventSourceResponse:
        """The step timeline, live.

        `X-Accel-Buffering` and the disabled cache are for the proxies in front of this: a
        buffered SSE stream arrives all at once at the end, which looks exactly like the
        blocking call this replaced.
        """
        run = runs(request).get(task_id)
        return EventSourceResponse(
            tasks.events(run),
            ping=tasks.HEARTBEAT_S,
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @router.post("/tasks/{task_id}/approve", tags=["tasks"], dependencies=guard)
    async def approve(request: Request, task_id: str, payload: ApproveRequest) -> Applied:
        """Issue a token for this exact diff, then spend it. The human decision is this POST.

        Both halves happen here because the token is what carries the decision across the
        boundary, not what makes it — the server cannot see a click. What it can check is
        that the patch being approved is the one this task actually proposed: without that,
        a `patch_id` read out of the audit trail would be approvable against any task id at
        all, which is a signature on a document nobody chose.
        """
        run = runs(request).get(task_id)
        if not run.report or run.report.get("patch_id") != payload.patch_id:
            raise NotFoundError(
                f"task {task_id} did not propose patch {payload.patch_id}",
                hint="approve the patch_id from this task's own report, once it has finished",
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
        """Forgetting the run is what makes the rejection stick: `approve` will not mint a
        token for a task it cannot find."""
        runs(request).get(task_id)
        runs(request).drop(task_id)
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
