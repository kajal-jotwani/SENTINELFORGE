"""Self-seed the corpus so an incognito visitor lands on a working system (§12.3).

Idempotent via content hashes, so a warm restart is a no-op and a cold start rebuilds —
which is what makes an ephemeral free-tier disk survivable.
"""

import asyncio
import base64
import logging
from pathlib import Path
from typing import Any

from packages.core.errors import SentinelError

from .mcp_client import McpClient

logger = logging.getLogger("sentinelforge.api")

SAMPLE_ROOT = Path(__file__).resolve().parent.parent.parent / "sample_data"
PER_FILE_TIMEOUT_S = 60.0


async def seed(client: McpClient, root: Path = SAMPLE_ROOT) -> int:
    """Ingest `sample_data/`. Returns how many documents were accepted."""
    if not root.is_dir():
        logger.warning("bootstrap_skipped", extra={"reason": f"no {root}"})
        return 0

    accepted = 0
    for collection, directory in (("docs", root / "docs"), ("repo", root / "repo")):
        if not directory.is_dir():
            continue
        for path in sorted(directory.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            if await _ingest(client, path, path.relative_to(directory), collection):
                accepted += 1

    logger.info("bootstrap_complete", extra={"documents": accepted})
    return accepted


async def _ingest(client: McpClient, path: Path, name: Path, collection: str) -> bool:
    """One document. A failure is logged and skipped: a corpus that seeds nine of ten files
    is far better than a server that will not start over the tenth."""
    data = path.read_bytes()
    try:
        # Sent as base64 unless it is genuinely UTF-8 text. A PDF that happens to decode is
        # still not text, and the ones that do not would otherwise be dropped silently —
        # taking the only document with page-level citations with them.
        payload: dict[str, Any] = {"filename": str(name), "collection": collection}
        try:
            payload["content"] = data.decode("utf-8")
        except UnicodeDecodeError:
            payload |= {"content": base64.b64encode(data).decode(), "base64_encoded": True}

        async with asyncio.timeout(PER_FILE_TIMEOUT_S):
            await client.call("ingest_content", payload)
        return True
    except (SentinelError, TimeoutError) as exc:
        logger.warning("bootstrap_file_skipped", extra={"file": str(name), "reason": str(exc)})
        return False
