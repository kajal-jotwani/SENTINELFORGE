"""Request identity, structured logging, rate limiting, and the upload guard.

Each of these is a §4.4 "secure default". They are middleware rather than per-route
decorators so a route added later inherits them instead of remembering them.

They *return* an error response rather than raising one. Starlette installs the app's
exception handlers inside the user middleware stack, so an exception raised here would
bypass them and surface as a bare 500 — losing the code, the hint and the request id.
`error_response` is the one place the envelope is built, and the app's handler calls it too,
so the two paths cannot drift.
"""

import logging
import time
from collections import defaultdict
from collections.abc import Awaitable, Callable

from fastapi import Request, Response
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from packages.core.errors import InvalidInputError, RateLimitedError, SentinelError
from packages.core.logging import bind_request_id, get_request_id

Handler = Callable[[Request], Awaitable[Response]]

# Tighter on the expensive routes. A task runs a sandbox; a question embeds and searches.
EXPENSIVE_PREFIXES = ("/api/ask", "/api/tasks", "/api/sandbox")


def error_response(exc: SentinelError) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content=exc.api_envelope(current_request_id()))


def current_request_id() -> str:
    return get_request_id() or "unbound"


class RequestIdMiddleware(BaseHTTPMiddleware):
    """One id per request, echoed to the client and carried into MCP calls and audit events.

    The client may supply one so a trace can span a browser session. What it sends is
    filtered to an id-shaped alphabet and capped: this value is echoed into a response
    header and written into every log line, so a CR or LF in it is response splitting and
    an unbounded one is a log flood.
    """

    async def dispatch(self, request: Request, call_next: Handler) -> Response:
        supplied = "".join(
            character
            for character in request.headers.get("X-Request-ID", "")[:64]
            if character.isalnum() or character in "._-"
        )
        request_id = bind_request_id(supplied or None)
        request.state.request_id = request_id

        started = time.monotonic()
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id

        logging.getLogger("sentinelforge.api").info(
            "request",
            extra={
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "duration_ms": int((time.monotonic() - started) * 1000),
            },
        )
        return response


class RateLimitMiddleware(BaseHTTPMiddleware):
    """In-process token bucket per client, per route class.

    In-process is the honest choice for a single free-tier instance: a shared store would
    need a database the free tier expires. Documented as a limitation rather than implied
    to be distributed.
    """

    def __init__(self, app: object, per_minute: int, expensive_per_minute: int) -> None:
        super().__init__(app)  # type: ignore[arg-type]
        self._per_minute = per_minute
        self._expensive = expensive_per_minute
        self._buckets: dict[tuple[str, str], list[float]] = defaultdict(list)

    async def dispatch(self, request: Request, call_next: Handler) -> Response:
        if request.method == "OPTIONS" or not request.url.path.startswith("/api/"):
            return await call_next(request)

        expensive = request.url.path.startswith(EXPENSIVE_PREFIXES)
        limit = self._expensive if expensive else self._per_minute
        client = request.client.host if request.client else "unknown"
        key = (client, "expensive" if expensive else "standard")

        now = time.monotonic()
        window = [stamp for stamp in self._buckets[key] if now - stamp < 60.0]
        self._buckets[key] = window
        if len(window) >= limit:
            return error_response(
                RateLimitedError(
                    f"rate limit of {limit} requests per minute reached",
                    hint=f"wait {int(60 - (now - window[0])) + 1}s and retry",
                )
            )

        window.append(now)
        return await call_next(request)


class BodySizeMiddleware(BaseHTTPMiddleware):
    """Refuse an oversized body before the route sees it.

    Content-Length is a claim, so the stream is counted as it arrives: a lying or absent
    header would otherwise walk straight past the limit. Assigning `_body` is what keeps the
    request readable — `BaseHTTPMiddleware` hands downstream an *empty* body once the stream
    has been consumed here.
    """

    def __init__(self, app: object, max_bytes: int) -> None:
        super().__init__(app)  # type: ignore[arg-type]
        self._max = max_bytes

    async def dispatch(self, request: Request, call_next: Handler) -> Response:
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > self._max:
            return error_response(self._too_large())

        if request.method in {"POST", "PUT", "PATCH"}:
            total = 0
            chunks: list[bytes] = []
            async for chunk in request.stream():
                total += len(chunk)
                if total > self._max:
                    return error_response(self._too_large())
                chunks.append(chunk)
            request._body = b"".join(chunks)

        return await call_next(request)

    def _too_large(self) -> SentinelError:
        return InvalidInputError(
            f"request body exceeds the {self._max} byte limit",
            hint=f"send less than {self._max // 1024} KiB, or split the upload",
        )
