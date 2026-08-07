"""The app factory: middleware, error handlers, routes.

Secure defaults (§9.3) are middleware rather than per-route decorators, so a route added
later inherits them instead of remembering them.
"""

import asyncio
import contextlib
from collections.abc import AsyncIterator
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from packages.core import VERSION
from packages.core.config import Settings, get_settings
from packages.core.errors import SentinelError
from packages.core.logging import configure_logging

from . import bootstrap, errors, routes, tasks
from .mcp_client import McpClient
from .middleware import BodySizeMiddleware, RateLimitMiddleware, RequestIdMiddleware

STATIC_DIR = Path(__file__).resolve().parent.parent.parent / "static"


def create_app(settings: Settings | None = None) -> FastAPI:
    resolved = settings or get_settings()
    configure_logging(resolved.log_level)

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        client = McpClient(settings=resolved)
        app.state.mcp = client
        app.state.tasks = tasks.Registry()
        # Strong references to in-flight runs. `asyncio.create_task` only keeps a weak one,
        # so without this a task can be collected mid-run.
        app.state.running = set[asyncio.Task[None]]()
        app.state.settings = resolved
        # A boundary that fails to start is reported by /api/health as degraded rather than
        # crashing the process: a server that can say why it is broken beats one that is
        # merely absent.
        with contextlib.suppress(SentinelError):
            await client.start()
            await bootstrap.seed(client)
        yield
        await client.close()

    app = FastAPI(
        title="SentinelForge",
        version=VERSION,
        summary="Privacy-first AI developer platform: MCP server, local RAG, sandboxed agent.",
        lifespan=lifespan,
    )

    origins = resolved.cors_origins
    app.add_middleware(BodySizeMiddleware, max_bytes=resolved.max_upload_bytes)
    app.add_middleware(
        RateLimitMiddleware,
        per_minute=resolved.rate_limit_per_minute,
        expensive_per_minute=resolved.rate_limit_expensive_per_minute,
    )
    app.add_middleware(RequestIdMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        # A wildcard *and* credentials is the pair browsers refuse outright, so configuring
        # it leaves a control that only appears to work. Whoever set `*` meant "any origin
        # may read this", which is only coherent without credentials.
        allow_credentials="*" not in origins,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization", "X-Request-ID"],
        # Without this the browser hides the header, and the id §9.4 promises for tracing a
        # request is unreadable by the one client that most needs to quote it.
        expose_headers=["X-Request-ID"],
    )

    errors.register(app)
    app.include_router(routes.build(resolved))

    if STATIC_DIR.is_dir():
        app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="web")

    return app


app = create_app()
