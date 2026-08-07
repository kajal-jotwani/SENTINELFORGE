"""Step records streamed to the client while a tool is still running.

The agent loop takes 30-180 seconds. Without this the client has one blocking call and
nothing to show, so a "live step timeline" would have to be either a fake animation or a
list that appears all at once when the work is already over.

MCP has progress notifications for exactly this, and they are a better fit than inventing a
side channel: the client asks for them by sending a progress token, the server sends
`progress`, `total` and `message` against that token, and a client that did not ask gets
nothing. The token is per request, so nothing here has to know about tasks or sessions.

The reporter is a contextvar rather than an argument because it would otherwise have to be
threaded through `registry.invoke` into every tool signature, for the one tool that streams.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - import cycle at runtime, types only
    from mcp.server.session import ServerSession


@dataclass(frozen=True)
class Reporter:
    """Sends progress against one request's token."""

    session: "ServerSession"
    token: str | int
    total: float

    async def send(self, ordinal: int, message: str) -> None:
        await self.session.send_progress_notification(
            progress_token=self.token,
            progress=float(ordinal),
            total=self.total,
            message=message,
        )


_current: ContextVar[Reporter | None] = ContextVar("progress_reporter", default=None)


@contextmanager
def reporting(context: Any, meta: Any | None, total: float) -> Iterator[None]:
    """Bind a reporter for this request, if the client asked for progress.

    Takes the whole context rather than the session so that a caller with neither — a test
    driving the handler directly, a transport that supplies no session — is a no-op instead
    of an AttributeError on a path that has nothing to report anyway.
    """
    # `RequestParamsMeta` is a TypedDict; the SDK normalises the wire's `progressToken`
    # to `progress_token` on the way in.
    token = (meta or {}).get("progress_token") if meta is not None else None
    session = getattr(context, "session", None)
    if token is None or session is None:
        yield
        return

    reset = _current.set(Reporter(session=session, token=token, total=total))
    try:
        yield
    finally:
        _current.reset(reset)


def current() -> Reporter | None:
    """The reporter for the request being handled, or None if nobody is listening."""
    return _current.get()
