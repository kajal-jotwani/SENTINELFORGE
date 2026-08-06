"""Injected into the sandboxed interpreter via PYTHONPATH. Never imported by the server.

CPython imports `sitecustomize` automatically at startup, before any user code runs. That
makes it the earliest point at which the child can be modified from outside, without
patching the interpreter or trusting the program to cooperate.

This is defence in depth, not the whole network control. The command allowlist contains no
network binary and no shell to compose one with, so a non-Python child has no way out
either. This closes the Python-shaped hole.

**`socket.socket` is replaced by a subclass, not by a function.** The standard library
subclasses it — `ssl.SSLSocket(socket)` is evaluated at import time — so replacing the class
with a function breaks `import ssl`, and therefore `pytest`, and therefore the entire Python
test workflow the sandbox exists to run. A blocked sandbox that cannot run tests is not a
safer sandbox; it is a broken one. Keeping it a class means the type still composes and only
*use* fails.

The error names the control, so a developer reading a failing sandbox run learns the rule
rather than debugging a mysterious connection refusal.
"""

import socket


class SandboxNetworkBlockedError(OSError):
    pass


_MESSAGE = (
    "network access is disabled in the SentinelForge sandbox; "
    "enabling it requires explicit human approval"
)

_real_socket = socket.socket


class _BlockedSocket(_real_socket):
    """Constructible as a type, unusable as a socket."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        raise SandboxNetworkBlockedError(_MESSAGE)

    def connect(self, *args: object, **kwargs: object) -> None:
        raise SandboxNetworkBlockedError(_MESSAGE)

    def connect_ex(self, *args: object, **kwargs: object) -> int:
        raise SandboxNetworkBlockedError(_MESSAGE)

    def bind(self, *args: object, **kwargs: object) -> None:
        raise SandboxNetworkBlockedError(_MESSAGE)


def _blocked(*_args: object, **_kwargs: object) -> None:
    raise SandboxNetworkBlockedError(_MESSAGE)


# Every entry point that can produce or use a connection, not just socket.socket:
# create_connection and the getaddr* family are separate C-level paths, and leaving any of
# them would leave a way to resolve or connect around the class replacement.
socket.socket = _BlockedSocket  # type: ignore[misc]
socket.create_connection = _blocked  # type: ignore[assignment]
socket.create_server = _blocked  # type: ignore[assignment]
socket.getaddrinfo = _blocked  # type: ignore[assignment]
socket.gethostbyname = _blocked  # type: ignore[assignment]
socket.gethostbyname_ex = _blocked  # type: ignore[assignment]
