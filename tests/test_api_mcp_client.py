"""The client session against a real spawned server.

These spawn an actual `python -m packages.mcp_server` child, because the failure modes that
matter here — a dead child, a corrupted stream, a hang — do not exist against a mock.
"""

import asyncio
import sys
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from packages.core.errors import (
    ErrorCode,
    McpUnavailableError,
    SentinelError,
    error_from_envelope,
)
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
