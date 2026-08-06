"""The client session against a real spawned server.

These spawn an actual `python -m packages.mcp_server` child, because the failure modes that
matter here — a dead child, a corrupted stream, a hang — do not exist against a mock.
"""

import asyncio
import os
import signal
import sys
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from packages.core.config import Provider, Settings
from packages.core.errors import (
    ErrorCode,
    McpUnavailableError,
    SentinelError,
    error_from_envelope,
)
from packages.core.logging import bind_request_id
from services.api.mcp_client import McpClient

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
async def client() -> AsyncIterator[McpClient]:
    session = McpClient(python=sys.executable, cwd=str(REPO_ROOT))
    await session.start()
    try:
        yield session
    finally:
        await session.close()


async def test_the_client_discovers_the_servers_tools(client: McpClient) -> None:
    names = {tool.name for tool in client.tools}
    assert {"ingest_content", "retrieve_context", "inspect_repository"} <= names


async def test_discovered_tools_carry_their_schema(client: McpClient) -> None:
    """The API renders these to the System screen; a name alone is not a contract."""
    inspect = next(t for t in client.tools if t.name == "inspect_repository")
    assert inspect.input_schema["additionalProperties"] is False
    assert "mode" in inspect.input_schema["required"]
    assert len(inspect.description) > 20


async def test_a_tool_call_crosses_the_boundary_and_returns_data(client: McpClient) -> None:
    result = await client.call("ping", {"echo": "across the boundary"})
    assert result["echo"] == "across the boundary"
    assert result["server"] == "sentinelforge"


async def test_a_tool_error_keeps_its_code_across_the_boundary(client: McpClient) -> None:
    """Flattening every tool failure into 500 at the transport would lose the vocabulary."""
    with pytest.raises(SentinelError) as excinfo:
        await client.call("ping", {"unknown_field": 1})

    assert excinfo.value.code is ErrorCode.INVALID_INPUT
    assert "unknown_field" in excinfo.value.hint


async def test_an_unknown_tool_is_an_actionable_error(client: McpClient) -> None:
    with pytest.raises(SentinelError) as excinfo:
        await client.call("definitely_not_a_tool", {})
    assert excinfo.value.code is ErrorCode.INVALID_INPUT


async def test_calls_are_serialised_so_the_stream_is_not_interleaved(
    client: McpClient,
) -> None:
    """stdio is one duplex stream; concurrent use corrupts frames rather than racing safely."""
    results = await asyncio.gather(*(client.call("ping", {"echo": f"n{n}"}) for n in range(12)))
    assert [r["echo"] for r in results] == [f"n{n}" for n in range(12)]


async def test_a_dead_child_yields_mcp_unavailable_and_then_recovers(
    client: McpClient,
) -> None:
    """The acceptance criterion: never a hang, and the next call reconnects."""
    await client.call("ping", {})
    await client.close()
    assert client.connected is False

    result = await client.call("ping", {"echo": "after reconnect"})
    assert result["echo"] == "after reconnect"
    assert client.connected is True


async def test_a_server_that_cannot_start_fails_fast_with_a_hint() -> None:
    """Rather than blocking a request until something times out much further up."""
    broken = McpClient(python="/nonexistent/python", cwd=str(REPO_ROOT))
    with pytest.raises(McpUnavailableError) as excinfo:
        await broken.start()
    assert excinfo.value.code is ErrorCode.MCP_UNAVAILABLE
    assert excinfo.value.retryable is True


async def test_an_unstarted_client_reports_not_connected() -> None:
    assert McpClient().connected is False


async def test_a_probe_notices_a_child_that_died_without_telling_anyone(
    client: McpClient,
) -> None:
    """#21's acceptance criterion, and §6.3's "never lies about being healthy".

    `connected` is a flag nothing updates when the process dies, so a health check reading
    it answers `ok` forever. Measured against a real `SIGKILL` rather than a closed session,
    because closing is the one death the client already knows about.
    """
    await client.call("ping", {})
    assert await client.probe() is True

    for pid in _server_children():
        os.kill(pid, signal.SIGKILL)
    await asyncio.sleep(0.2)

    assert await client.probe() is False
    assert client.last_error


async def test_a_probe_does_not_restart_the_server_behind_the_operators_back(
    client: McpClient,
) -> None:
    """A probe that reconnects reports `ok` for a server it just started, and pays a cold
    start to do it — so the fault is invisible in exactly the endpoint meant to show it."""
    for pid in _server_children():
        os.kill(pid, signal.SIGKILL)
    await asyncio.sleep(0.2)

    assert await client.probe() is False
    assert client.connected is False, "the probe reconnected instead of reporting the failure"


def _server_children() -> list[int]:
    """Pids of MCP servers spawned by this test process."""
    found = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            cmdline = (entry / "cmdline").read_bytes().decode(errors="replace")
            status = (entry / "status").read_text()
        except OSError:
            continue
        parent = next(
            (int(line.split()[1]) for line in status.splitlines() if line.startswith("PPid:")), 0
        )
        if "packages.mcp_server" in cmdline and parent == os.getpid():
            found.append(int(entry.name))
    return found


# --- configuration and identity cross the boundary -------------------------------------------


async def test_the_child_is_configured_by_this_process_not_by_defaults(
    tmp_path: Path, tiny_model_dir: Path
) -> None:
    """The SDK's default child environment is HOME, PATH, SHELL, TERM and nothing else.

    Left at that, a deployment that sets DB_PATH or the provider key would find the process
    that actually uses them running on defaults, silently. `system_status` is asked because
    it reports what the *child* resolved, not what this process configured — and the
    default is `ollama`, so reading back `deterministic` can only have come from here.
    """
    settings = Settings(
        db_path=str(tmp_path / "child.db"),
        default_provider=Provider.DETERMINISTIC,
        embedding_model_path=str(tiny_model_dir),
    )
    async with McpClient(python=sys.executable, cwd=str(REPO_ROOT), settings=settings) as session:
        status = await session.call("system_status", {})

    assert status["provider"] == "deterministic"
    assert (tmp_path / "child.db").exists(), "the child opened a different database"


async def test_the_request_id_reaches_an_audit_event_written_in_the_child(
    tmp_path: Path, tiny_model_dir: Path
) -> None:
    """§9.4's claim, end to end: one id traces a request into an execution.

    The id cannot ride in `arguments` — every tool input model is extra="forbid" — so it
    travels as `_meta`. Asserted through an audit row the child wrote rather than through
    the call succeeding, because attaching metadata nobody reads also succeeds.
    """
    settings = Settings(
        db_path=str(tmp_path / "audit.db"),
        default_provider=Provider.DETERMINISTIC,
        embedding_model_path=str(tiny_model_dir),
    )
    bind_request_id("trace-me-0001")

    async with McpClient(python=sys.executable, cwd=str(REPO_ROOT), settings=settings) as session:
        await session.call("run_sandbox", {"command": ["ls"]})
        events = await session.call("read_audit", {"limit": 10})

    written = [event for event in events["events"] if event["kind"] == "command_executed"]
    assert written, "the run wrote no audit event"
    assert written[0]["request_id"] == "trace-me-0001"


# --- envelope reconstruction ---------------------------------------------------------------


def test_each_envelope_code_rebuilds_its_own_exception_type() -> None:
    for code in ErrorCode:
        rebuilt = error_from_envelope(
            {"code": code.value, "message": "m", "hint": "h"}, fallback="f"
        )
        assert rebuilt.code is code


def test_an_unrecognised_code_degrades_to_internal_rather_than_crashing() -> None:
    rebuilt = error_from_envelope({"code": "FROM_THE_FUTURE"}, fallback="fallback message")
    assert rebuilt.code is ErrorCode.INTERNAL
    assert rebuilt.message == "fallback message"
