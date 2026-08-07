"""The API's MCP client session: `python -m packages.mcp_server` over stdio.

Two consequences of stdio shape this module:

- It is a single duplex stream, so concurrent use interleaves frames and corrupts the
  session. Every call is serialised behind one lock, which on a 0.1-CPU instance is the
  right behaviour anyway.
- The child is a process, so it can die. When it does, calls fail with a structured
  `MCP_UNAVAILABLE` and the next call reconnects with backoff.
"""

import asyncio
import contextlib
import json
import logging
import sys
from dataclasses import dataclass, field
from types import TracebackType
from typing import Any, Self, cast

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, get_default_environment, stdio_client
from mcp.shared.dispatcher import ProgressFnT
from mcp.types import RequestParamsMeta

from packages.core.config import Settings, get_settings
from packages.core.errors import McpUnavailableError, SentinelError, error_from_envelope
from packages.core.logging import REQUEST_ID_META_KEY, get_request_id

logger = logging.getLogger(__name__)

# Generous: a cold start on a 0.1-CPU instance imports numpy and the embedding model
# before it can answer, and failing a request because the boundary was slow rather than
# broken is the wrong trade.
CONNECT_TIMEOUT_S = 90.0
# Above every tool's own budget (`run_task` is 180 s). Below it, a long task trips the
# client timeout, the transport handler tears down a healthy child mid-run, and the retry
# loop starts the whole agent loop again — three runs and a misleading MCP_UNAVAILABLE for
# what was really a timeout.
CALL_TIMEOUT_S = 240.0
PROBE_TIMEOUT_S = 5.0
BACKOFF_SECONDS = (0.0, 0.5, 2.0)


@dataclass
class ToolDescription:
    name: str
    description: str
    input_schema: dict[str, Any] = field(default_factory=dict)


class McpClient:
    """Owns one session for the process lifetime. Not safe to use before `start()`."""

    def __init__(
        self,
        python: str | None = None,
        cwd: str | None = None,
        settings: Settings | None = None,
    ) -> None:
        # See `Settings.child_environment`: without it the SDK hands the child four
        # variables and it runs the whole deployment on defaults.
        self._params = StdioServerParameters(
            command=python or sys.executable,
            args=["-m", "packages.mcp_server"],
            cwd=cwd,
            env=get_default_environment() | (settings or get_settings()).child_environment(),
        )
        self._lock = asyncio.Lock()
        self._session: ClientSession | None = None
        self._stack: contextlib.AsyncExitStack | None = None
        self._tools: list[ToolDescription] = []
        self._last_error: str | None = None

    # --- lifecycle ----------------------------------------------------------------

    async def start(self) -> None:
        async with self._lock:
            await self._connect_locked()

    async def close(self) -> None:
        async with self._lock:
            await self._teardown_locked()

    async def __aenter__(self) -> Self:
        await self.start()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.close()

    async def _connect_locked(self) -> None:
        stack = contextlib.AsyncExitStack()
        try:
            async with asyncio.timeout(CONNECT_TIMEOUT_S):
                read, write = await stack.enter_async_context(stdio_client(self._params))
                session = await stack.enter_async_context(ClientSession(read, write))
                await session.initialize()
                listed = await session.list_tools()
        except Exception as exc:
            await stack.aclose()
            self._last_error = f"{type(exc).__name__}: {exc}"
            raise McpUnavailableError(
                "the MCP server did not start",
                hint="check the server log; the API cannot serve core operations without it",
                detail=self._last_error,
            ) from exc

        self._stack = stack
        self._session = session
        self._tools = [
            ToolDescription(
                name=tool.name,
                description=tool.description or "",
                input_schema=dict(tool.input_schema or {}),
            )
            for tool in listed.tools
        ]
        self._last_error = None
        logger.info("mcp_connected", extra={"tools": [t.name for t in self._tools]})

    async def _teardown_locked(self) -> None:
        stack, self._stack = self._stack, None
        self._session = None
        if stack is not None:
            # A child that already died makes close() raise; the session is going away
            # either way and re-raising here would mask the original failure.
            with contextlib.suppress(Exception):
                await stack.aclose()

    # --- state --------------------------------------------------------------------

    @property
    def connected(self) -> bool:
        return self._session is not None

    @property
    def tools(self) -> list[ToolDescription]:
        return list(self._tools)

    @property
    def last_error(self) -> str | None:
        return self._last_error

    async def probe(self, timeout: float = PROBE_TIMEOUT_S) -> bool:
        """Ask the server whether it is there, rather than reading a flag.

        `connected` is `self._session is not None`, and nothing sets it to None when the
        child dies — only a failed call does. A health check built on it therefore answers
        `ok` forever after the process is gone, which is the one thing §6.3 says this must
        never do.
        """
        if self._lock.locked():
            # Calls are serialised on one lock, so probing during a 3-minute task would
            # queue behind it and time out on a boundary that is demonstrably working.
            return self._session is not None
        if self._session is None:
            return False

        async with self._lock:
            try:
                async with asyncio.timeout(timeout):
                    await self._call_locked("ping", {})
            except Exception as exc:
                # Deliberately not `call()`: that reconnects, so the probe would report `ok`
                # for a server it had just restarted, after blocking the health check on a
                # cold start. Dropping the session leaves the next real call to reconnect.
                self._last_error = f"{type(exc).__name__}: {exc}"
                await self._teardown_locked()
                return False
        return True

    # --- calls --------------------------------------------------------------------

    async def call(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        on_progress: ProgressFnT | None = None,
    ) -> dict[str, Any]:
        """Invoke a tool. Reconnects once on a dead child; never hangs.

        `on_progress` opts into MCP progress notifications: the SDK mints a token, sends it
        with the request, and routes what comes back to the callback. Nothing is sent to a
        caller that did not ask.

        Raises `SentinelError` — either the one the tool returned, rebuilt from its
        envelope, or `MCP_UNAVAILABLE` if the boundary itself is down.
        """
        async with self._lock:
            for attempt, delay in enumerate(BACKOFF_SECONDS):
                if delay:
                    await asyncio.sleep(delay)
                if self._session is None:
                    try:
                        await self._connect_locked()
                    except McpUnavailableError:
                        if attempt == len(BACKOFF_SECONDS) - 1:
                            raise
                        continue

                try:
                    return await self._call_locked(name, arguments, on_progress)
                except SentinelError:
                    raise
                except Exception as exc:
                    # A transport failure means the child is gone. Drop the session so the
                    # next attempt reconnects rather than writing into a closed pipe.
                    logger.warning("mcp_call_failed", extra={"tool": name, "attempt": attempt})
                    self._last_error = f"{type(exc).__name__}: {exc}"
                    await self._teardown_locked()

            raise McpUnavailableError(
                f"the MCP server is unreachable, so {name} could not run",
                hint="retry shortly; /api/health reports the boundary state",
                detail=self._last_error,
            )

    async def _call_locked(
        self,
        name: str,
        arguments: dict[str, Any] | None,
        on_progress: ProgressFnT | None = None,
    ) -> dict[str, Any]:
        session = self._session
        if session is None:
            raise McpUnavailableError(
                "no MCP session", hint="the client is not started; this is a server defect"
            )

        # `RequestParamsMeta` is a TypedDict with `extra_items=Any`, and a namespaced key
        # cannot be spelled as a literal, so the mapping is built and cast here.
        request_id = get_request_id()
        meta: RequestParamsMeta | None = None
        if request_id:
            meta = cast("RequestParamsMeta", {REQUEST_ID_META_KEY: request_id})
        async with asyncio.timeout(CALL_TIMEOUT_S):
            result = await session.call_tool(
                name, arguments or {}, meta=meta, progress_callback=on_progress
            )

        payload = result.structured_content
        if payload is None and result.content:
            first = result.content[0]
            text = getattr(first, "text", None)
            payload = json.loads(text) if text else None

        if result.is_error:
            # The tool already produced {code, message, hint, retryable}. Rebuilding the
            # matching exception keeps one error vocabulary across the boundary instead of
            # flattening every failure into 500.
            raise error_from_envelope(payload or {}, fallback=f"{name} failed")

        return payload or {}
