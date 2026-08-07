"""The task event stream (#26).

The claim is that a client sees the timeline *while* the agent is working, so the tests
assert ordering and arrival rather than the final contents — which the state route already
covers. `tests/test_api_mcp_client.py` proves the steps really cross the process boundary as
MCP progress notifications; this covers the HTTP stream above that.
"""

import asyncio
import json
from typing import Any

import pytest

from api_harness import PROGRESS_STEPS, FakeMcp, build_client, run_task
from services.api import tasks


def parse(body: str) -> list[tuple[str, Any]]:
    """SSE frames, as (event, data). Comment lines are heartbeats and carry no data."""
    events = []
    for frame in body.replace("\r\n", "\n").split("\n\n"):
        name = data = None
        for line in frame.splitlines():
            if line.startswith("event:"):
                name = line.removeprefix("event:").strip()
            elif line.startswith("data:"):
                data = json.loads(line.removeprefix("data:").strip())
        if name is not None:
            events.append((name, data))
    return events


def stream(client: Any, task_id: str) -> list[tuple[str, Any]]:
    with client.stream("GET", f"/api/tasks/{task_id}/events") as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        return parse(b"".join(response.iter_bytes()).decode())


def test_the_stream_delivers_every_step_in_order_then_the_report() -> None:
    """The acceptance criterion: ordered delivery through to `final_report`."""
    client = build_client()
    state = run_task(client)

    events = stream(client, state["task_id"])
    steps = [data for name, data in events if name == "step"]

    assert [step["step"] for step in steps] == [line.split("|")[0] for line in PROGRESS_STEPS]
    assert [step["ordinal"] for step in steps] == sorted(step["ordinal"] for step in steps)
    assert events[-1][0] == "report"
    assert events[-1][1]["execution_status"] == "ran_passed"


async def test_a_slow_reader_is_not_silently_truncated() -> None:
    """The bug this replaced: the loop re-checked `run.finished` before every `get()`, so a
    run that ended while steps were still queued dropped all of them.

    Measured against a real server before the fix — 14 steps recorded, one frame delivered,
    and the browser showed a one-line timeline for a seven-step task.

    Reproduced deterministically rather than with sleeps: the reader is parked on `get()`
    with an empty history, then every step *and* the finish happen before it is scheduled
    again. That is the ordering a back-pressured socket produces, without the socket.
    """
    run = tasks.Run(task_id="t1", prompt="p")
    delivered: list[dict[str, str]] = []

    async def drain() -> None:
        async for event in tasks.events(run):
            delivered.append(event)

    reader = asyncio.create_task(drain())
    await asyncio.sleep(0)  # let it register its watcher and park on the queue

    for ordinal in range(1, 8):
        run.record(tasks.Step(ordinal=ordinal, total=7, step=f"s{ordinal}", summary=""))
    run.finish("done", report={"execution_status": "ran_passed"})

    await asyncio.wait_for(reader, timeout=5)

    steps = [event for event in delivered if event["event"] == "step"]
    assert len(steps) == 7, f"a finished run dropped queued steps: delivered {len(steps)} of 7"
    assert delivered[-1]["event"] == "report"


async def test_a_stream_opened_after_the_run_finished_still_terminates() -> None:
    """The other half, and the reason draining to the sentinel alone is not enough: the
    sentinel went to the watchers that existed when the run finished, and a stream opened
    afterwards would wait for one that is never coming."""
    run = tasks.Run(task_id="t1", prompt="p")
    run.record(tasks.Step(ordinal=1, total=7, step="analyse", summary=""))
    run.finish("done", report={"execution_status": "ran_passed"})

    async def drain() -> list[dict[str, str]]:
        return [event async for event in tasks.events(run)]

    # The bug this guards against is a hang, so the timeout is the assertion. Without it the
    # regression is a job that runs until CI kills it, with no failing test to point at.
    delivered = await asyncio.wait_for(drain(), timeout=5)
    assert [event["event"] for event in delivered] == ["step", "report"]


def test_a_client_that_connects_late_is_not_shown_half_a_story() -> None:
    """Every step is kept, so a reconnect replays the history before the live feed. Without
    that, a tab reopened mid-run shows a timeline starting at step 5."""
    client = build_client()
    state = run_task(client)

    assert len([1 for name, _ in stream(client, state["task_id"]) if name == "step"]) == len(
        PROGRESS_STEPS
    )


def test_a_failed_run_ends_the_stream_with_the_error_envelope() -> None:
    """Not a silent close: a stream that just stops is indistinguishable from a dropped
    connection, and the client would sit waiting for a step that is never coming."""
    from packages.core.errors import ProviderUnavailableError

    fake = FakeMcp(run_task=ProviderUnavailableError("no provider", hint="use deterministic"))
    client = build_client(fake)
    state = run_task(client)

    name, data = stream(client, state["task_id"])[-1]
    assert name == "error"
    assert data["code"] == "PROVIDER_UNAVAILABLE"
    assert data["hint"]


def test_streaming_an_unknown_task_is_the_error_envelope_not_an_empty_stream() -> None:
    response = build_client().get("/api/tasks/never-created/events")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "NOT_FOUND"


# --- the pieces the HTTP layer sits on ----------------------------------------------------


async def test_a_watcher_registered_before_the_history_is_read_misses_nothing() -> None:
    """The gap this closes: read the history first, then subscribe, and a step that lands
    between the two is never sent to anyone."""
    run = tasks.Run(task_id="t1", prompt="p")
    run.record(tasks.Step(ordinal=1, total=7, step="analyse", summary="a"))

    collected: list[str] = []
    with run.watch() as queue:
        run.record(tasks.Step(ordinal=2, total=7, step="plan", summary="b"))
        collected.append(queue.get_nowait().step)  # type: ignore[union-attr]

    assert [step.step for step in run.steps] == ["analyse", "plan"]
    assert collected == ["plan"]


async def test_a_closed_tab_does_not_leave_a_queue_nobody_drains() -> None:
    run = tasks.Run(task_id="t1", prompt="p")
    with run.watch():
        pass
    run.record(tasks.Step(ordinal=1, total=7, step="analyse", summary="a"))
    assert run._watchers == []


def test_the_registry_evicts_the_oldest_run_first() -> None:
    registry = tasks.Registry(limit=2)
    for index in range(3):
        registry.start(f"t{index}", "p")

    assert len(registry) == 2
    with pytest.raises(Exception, match="no task"):
        registry.get("t0")
    assert registry.get("t2").task_id == "t2"
