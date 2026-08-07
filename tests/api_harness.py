"""A test app whose MCP boundary is a fake, shared by the route tests and rows 15-17.

The API's whole job is to be a client, so almost every route test is a question about what
crossed the boundary and what came back. `FakeMcp` records the former and scripts the
latter — validating both directions against the real tool models, because a fake that
accepts anything lets a route send a field the server would refuse, and a fake that returns
anything lets a route read a field the server would never send. Both have happened here.

`TestClient` is deliberately not used as a context manager: entering it runs the lifespan,
which spawns the real MCP server and seeds the corpus. The state the lifespan would set is
set directly instead, so this is the real app with one seam replaced.
"""

import time
from typing import Any

from fastapi import FastAPI
from pydantic import ValidationError
from starlette.testclient import TestClient

import packages.mcp_server  # noqa: F401 — importing registers every tool
from packages.core.config import Settings
from packages.core.errors import InvalidInputError
from packages.mcp_server.registry import REGISTRY
from services.api import tasks
from services.api.main import create_app
from services.api.mcp_client import ToolDescription

STEP = {"ordinal": 0, "step": "analyse", "status": "ok", "summary": "s", "payload": {}}

# What the server sends over progress notifications, in the wire format `run_task` uses:
# the step name, a pipe, then the summary.
PROGRESS_STEPS = [
    "analyse|Task understood as a code change over 1 file(s).",
    "plan|Retrieve the governing policy, inspect the target, patch, then test.",
    "retrieve|1 cited passage(s); 0 withheld.",
    "propose_patch|Patch touching textstats/analyze.py.",
    "sandbox_exec|The tests ran and passed.",
    "self_critique|Nothing has been written to the repository.",
    "final_report|Awaiting approval.",
]

DEFAULT_RESPONSES: dict[str, dict[str, Any]] = {
    "ping": {"server": "sentinelforge", "version": "0.1.0", "echo": ""},
    "system_status": {
        "version": "0.1.0",
        "mode": "offline",
        "provider": "deterministic",
        "model": "deterministic",
        "data_processing": "local",
        "offline": True,
        "embedding_backend": "model2vec",
        "embedding_dimensions": 256,
        "index": {
            "documents": 1,
            "chunks": 4,
            "embedded_chunks": 4,
            "quarantined_documents": 0,
        },
        "sandbox": {
            "backend": "subprocess",
            "network": "sitecustomize",
            "process_limit_enforced": True,
            "wall_timeout_s": 30,
            "memory_mb": 192,
            "max_processes": 64,
        },
        "capabilities": ["ingest_content", "retrieve_context"],
        "documents": [
            {
                "doc_id": "d1",
                "filename": "handbook.md",
                "collection": "docs",
                "media_type": "markdown",
                "byte_size": 512,
                "chunks": 4,
                "ingested_at": "2026-08-06T00:00:00Z",
                "injection_severity": "low",
            }
        ],
    },
    "ingest_content": {
        "doc_id": "d1",
        "filename": "handbook.md",
        "collection": "docs",
        "chunks_added": 4,
        "chunks_deduped": 0,
        "skipped_unchanged": False,
        "injection": {"severity": "low", "quarantined_chunks": 0},
    },
    "delete_document": {"doc_id": "d1", "deleted": True, "orphan_chunks_removed": 4},
    "retrieve_context": {
        "query": "q",
        "results": [
            {
                "chunk_id": "c1",
                "text": "Every public function must reject empty input.",
                "citation": "handbook.md Input validation",
                "filename": "handbook.md",
                "score": 0.81,
                "injection_severity": "low",
                "quarantined": False,
            }
        ],
        "quarantined_count": 1,
        "notice": "1 chunk(s) were withheld as likely prompt injection",
    },
    "run_task": {
        "report": {
            "task_id": "t1",
            "prompt": "add a guard",
            "status": "ok",
            "steps": [STEP],
            "patch_id": "a" * 64,
            "unified_diff": "--- a/x\n+++ b/x\n@@\n+guard\n",
            "execution_status": "ran_passed",
            "tests_passed": True,
            "execution_summary": "The tests ran and passed.",
            "critique": "approval is still required",
            "awaiting_approval": True,
        }
    },
    "issue_approval": {"token": "tok", "expires_at": "2026-08-06T00:00:00Z", "subject_sha256": "s"},
    "apply_patch": {"applied": True, "patch_id": "a" * 64, "files_written": ["x.py"]},
    "run_sandbox": {
        "status": "ran_passed",
        "exit_code": 0,
        "stdout": "9 passed",
        "stderr": "",
        "duration_ms": 42,
        "truncated": False,
        "violations": [],
        "limits": {
            "wall_timeout_s": 30,
            "cpu_seconds": 20,
            "memory_mb": 192,
            "max_processes": 64,
            "max_output_bytes": 262_144,
        },
        "network": "sitecustomize",
        "tests_passed": True,
    },
    "read_audit": {
        "events": [
            {
                "event_id": "e1",
                "ts": "2026-08-06T00:00:00Z",
                "request_id": "r1",
                "task_id": "t1",
                "kind": "command_executed",
                "severity": "low",
                "payload": {"command": ["pytest"]},
            }
        ]
    },
}

TOOLS = [
    ToolDescription(name=name, description=f"{name} description") for name in DEFAULT_RESPONSES
]


def _spec(name: str) -> Any:
    spec = REGISTRY.get(name)
    assert spec is not None, f"{name!r} is not a registered MCP tool"
    return spec


class FakeMcp:
    """Stands in for `McpClient`, and records what crossed the boundary."""

    def __init__(self, *, connected: bool = True, **overrides: Any) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.connected = connected
        self.tools = list(TOOLS) if connected else []
        self.last_error = None if connected else "ConnectionError: the child exited"
        self._overrides = overrides

    async def probe(self, timeout: float = 5.0) -> bool:
        return self.connected

    async def call(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        on_progress: Any = None,
    ) -> dict[str, Any]:
        self.calls.append((name, dict(arguments or {})))
        spec = _spec(name)
        try:
            spec.input_model.model_validate(arguments or {})
        except ValidationError as exc:
            raise InvalidInputError(
                f"{name}: input did not match the tool's schema", hint=str(exc)
            ) from exc

        # The real server streams the loop's steps back over progress notifications while
        # the call is still open. A fake that returned only the final report would let a
        # broken stream pass every test that matters.
        if on_progress is not None:
            for ordinal, step in enumerate(PROGRESS_STEPS, start=1):
                await on_progress(float(ordinal), float(len(PROGRESS_STEPS)), step)

        if name in self._overrides:
            value = self._overrides[name]
            if isinstance(value, Exception):
                raise value
            return dict(value)

        response = DEFAULT_RESPONSES[name]
        dumped: dict[str, Any] = spec.output_model.model_validate(response).model_dump(mode="json")
        return dumped

    async def close(self) -> None:
        self.connected = False

    def arguments_for(self, name: str) -> dict[str, Any]:
        """The most recent call to `name`, so a test that acts twice reads the second."""
        return next(payload for called, payload in reversed(self.calls) if called == name)

    @property
    def names(self) -> list[str]:
        return [name for name, _ in self.calls]


def build_app(fake: FakeMcp | None = None, **overrides: Any) -> FastAPI:
    settings = Settings(_env_file=None, **overrides)
    app = create_app(settings)
    app.state.mcp = fake or FakeMcp()
    app.state.tasks = tasks.Registry()
    app.state.running = set[Any]()
    app.state.settings = settings
    return app


def run_task(client: TestClient, prompt: str = "add a guard", **body: Any) -> dict[str, Any]:
    """POST a task and wait for the background run to finish.

    `POST /api/tasks` returns as soon as the run starts, so a test that asserted on the
    response would be asserting on an empty shell. This polls the state route, which is also
    what a browser without EventSource would do.
    """
    accepted = client.post("/api/tasks", json={"prompt": prompt, **body})
    assert accepted.status_code == 202, accepted.text
    task_id = accepted.json()["task_id"]

    for _ in range(200):
        state = client.get(f"/api/tasks/{task_id}").json()
        if state["status"] != "running":
            return dict(state)
        time.sleep(0.01)
    raise AssertionError(f"task {task_id} never finished")


def build_client(fake: FakeMcp | None = None, **overrides: Any) -> TestClient:
    """`raise_server_exceptions=False` so a 500 can be asserted on rather than re-raised.

    `ServerErrorMiddleware` re-raises after calling the handler so the server still logs the
    trace; without this the envelope test would never see the response the client gets.
    """
    return TestClient(build_app(fake, **overrides), raise_server_exceptions=False)
