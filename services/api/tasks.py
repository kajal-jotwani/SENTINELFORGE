"""In-flight agent runs, and the stream of what they are doing.

A task takes 30-180 seconds. Blocking the POST for that long gives the browser nothing to
show and puts the whole run behind one request that a proxy may cut. So the POST starts the
run and returns; the client watches `GET /api/tasks/{id}/events`.

Steps arrive as MCP progress notifications from the server (`packages/mcp_server/progress.py`)
and are fanned out to whoever is watching. Every step is also kept, so a client that
connects late — or reconnects — is sent the history before the live feed rather than joining
a story halfway through.

In memory, bounded, and gone on restart. The free tier has no persistent disk (§3.1), and a
task whose result outlives the process it ran in would need one.
"""

import asyncio
import contextlib
import json
import logging
from collections import OrderedDict
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass, field
from typing import Any, Literal

from packages.core.errors import NotFoundError, SentinelError

from .mcp_client import McpClient

logger = logging.getLogger("sentinelforge.api")

MAX_REMEMBERED_TASKS = 50
# Comment pings, sent by sse-starlette. An idle proxy closes a stream it thinks is dead,
# and a task can go a minute between steps while the sandbox runs.
HEARTBEAT_S = 15

Status = Literal["running", "done", "failed"]


@dataclass
class Step:
    ordinal: int
    total: int
    step: str
    summary: str


@dataclass
class Run:
    task_id: str
    prompt: str
    status: Status = "running"
    steps: list[Step] = field(default_factory=list)
    report: dict[str, Any] | None = None
    error: dict[str, Any] | None = None
    _watchers: list[asyncio.Queue[Step | None]] = field(default_factory=list)

    @property
    def finished(self) -> bool:
        return self.status != "running"

    def record(self, step: Step) -> None:
        self.steps.append(step)
        for watcher in self._watchers:
            watcher.put_nowait(step)

    def finish(self, status: Status, *, report: Any = None, error: Any = None) -> None:
        self.status = status
        self.report = report
        self.error = error
        for watcher in self._watchers:
            watcher.put_nowait(None)

    @contextlib.contextmanager
    def watch(self) -> Iterator["asyncio.Queue[Step | None]"]:
        """A queue that receives every step from now until the run ends.

        Registered for the life of the stream and removed on the way out, so a browser tab
        that closes mid-run does not leave a queue nobody drains.
        """
        queue: asyncio.Queue[Step | None] = asyncio.Queue()
        self._watchers.append(queue)
        try:
            yield queue
        finally:
            self._watchers.remove(queue)


class Registry:
    """Every run this process knows about, oldest evicted first."""

    def __init__(self, limit: int = MAX_REMEMBERED_TASKS) -> None:
        self._runs: OrderedDict[str, Run] = OrderedDict()
        self._limit = limit

    def start(self, task_id: str, prompt: str) -> Run:
        run = Run(task_id=task_id, prompt=prompt)
        self._runs[task_id] = run
        while len(self._runs) > self._limit:
            self._runs.popitem(last=False)
        return run

    def get(self, task_id: str) -> Run:
        run = self._runs.get(task_id)
        if run is None:
            raise NotFoundError(
                f"no task {task_id!r}",
                hint="create one with POST /api/tasks; runs are kept in memory only",
            )
        return run

    def drop(self, task_id: str) -> None:
        self._runs.pop(task_id, None)

    def __len__(self) -> int:
        return len(self._runs)


async def execute(client: McpClient, run: Run, target_files: list[str]) -> None:
    """Drive one run to completion. Never raises: the failure is the result."""

    async def on_progress(progress: float, total: float | None, message: str | None) -> None:
        step, _, summary = (message or "").partition("|")
        run.record(Step(ordinal=int(progress), total=int(total or 0), step=step, summary=summary))

    try:
        result = await client.call(
            "run_task",
            {"task_id": run.task_id, "prompt": run.prompt, "target_files": target_files},
            on_progress=on_progress,
        )
        run.finish("done", report=result["report"])
    except SentinelError as exc:
        logger.warning("task_failed", extra={"task_id": run.task_id, "code": exc.code.value})
        run.finish("failed", error=exc.mcp_envelope())
    except Exception as exc:
        logger.exception("task_crashed", extra={"task_id": run.task_id})
        run.finish(
            "failed",
            error={
                "code": "INTERNAL",
                "message": "the task did not complete",
                "hint": "check the server log for this task id",
                "retryable": False,
                "detail": type(exc).__name__,
            },
        )


async def events(run: Run) -> AsyncIterator[dict[str, str]]:
    """One run's timeline: history, then live, then the outcome.

    Yields the shape `sse-starlette` formats — yielding pre-formatted frames gets them
    wrapped a second time, so every line arrives as `data: event: step`.
    """
    with run.watch() as queue:
        # History first, and the watcher registered before it is read: a step that landed
        # between the two would otherwise fall in the gap and reach nobody.
        for seen in list(run.steps):
            yield _event("step", seen.__dict__)

        # Both conditions, and neither alone is enough. `while not run.finished` discards
        # everything still queued when the run ends — measured against a real server as 14
        # steps recorded and one frame delivered. Draining to the sentinel alone deadlocks a
        # stream opened *after* the run finished, because the sentinel went to the watchers
        # that existed at the time and this one did not.
        while not (run.finished and queue.empty()):
            incoming = await queue.get()
            if incoming is None:
                break
            yield _event("step", incoming.__dict__)

    # Always a terminal event. A stream that simply stops is indistinguishable from a
    # dropped connection, and the client would wait for a step that is never coming.
    if run.status == "done":
        yield _event("report", run.report or {})
    else:
        yield _event("error", run.error or {})


def _event(name: str, data: Any) -> dict[str, str]:
    return {"event": name, "data": json.dumps(data)}
