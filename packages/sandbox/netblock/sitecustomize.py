"""Injected into the sandboxed interpreter via PYTHONPATH. Never imported by the server.

CPython imports `sitecustomize` automatically at startup, before any user code runs. That
makes it the earliest point at which the child can be modified from outside, without
patching the interpreter or trusting the program to cooperate.

This is defence in depth, not the whole network control. The command allowlist contains no
network binary and no shell to compose one with, so a non-Python child has no way out
either. This closes the Python-shaped hole.

It is deliberately not subtle: the error names the control, so a developer reading a failing
sandbox run learns the rule rather than debugging a mysterious connection refusal.
"""

import socket


class SandboxNetworkBlockedError(OSError):
    pass


def _blocked(*_args: object, **_kwargs: object) -> None:
    raise SandboxNetworkBlockedError(
        "network access is disabled in the SentinelForge sandbox; "
        "enabling it requires explicit human approval"
    )


# Every entry point that can produce or use a connection, not just socket.socket: create_
# connection and the getaddr* family are separate C-level paths, and leaving any of them
# would leave a way to resolve or connect around the class patch.
socket.socket = _blocked  # type: ignore[assignment,misc]
socket.socket_class = _blocked  # type: ignore[attr-defined]
socket.create_connection = _blocked  # type: ignore[assignment]
socket.create_server = _blocked  # type: ignore[assignment]
socket.getaddrinfo = _blocked  # type: ignore[assignment]
socket.gethostbyname = _blocked  # type: ignore[assignment]
socket.gethostbyname_ex = _blocked  # type: ignore[assignment]
