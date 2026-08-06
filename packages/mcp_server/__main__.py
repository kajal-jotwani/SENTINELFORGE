"""stdio entrypoint: `python -m packages.mcp_server`.

Runnable standalone, so MCP Inspector or any other MCP client can connect to it directly.
That is third-party evidence the protocol implementation is real rather than a shape the
API happens to call.

Logs go to stderr. stdout is the protocol stream, and one stray print corrupts the session.
"""

import asyncio
import logging
import sys

import mcp.server.stdio

from packages.core.config import get_settings
from packages.core.logging import configure_logging

from .server import build_server


async def _serve() -> None:
    server = build_server()
    async with mcp.server.stdio.stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


def main() -> None:
    configure_logging(get_settings().log_level)
    # stdout carries the protocol. Anything the root logger would have written there is
    # redirected, because a single stray line ends the session with a parse error.
    logging.getLogger().handlers = [
        handler
        for handler in logging.getLogger().handlers
        if getattr(handler, "stream", None) is not sys.stdout
    ]
    asyncio.run(_serve())


if __name__ == "__main__":
    main()
