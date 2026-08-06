"""One decorator, so every tool guarantee is provable rather than a matter of discipline.

The brief asks for typed schemas, strict validation, structured responses, actionable
errors and timeouts on every tool. Applying those per tool means one chance to forget
them per tool. Applying them in one place means a test can walk the registry and assert them for all
tools at once, including tools that do not exist yet.

The advertised JSON Schema is generated from the same Pydantic model the handler validates
against, so the published contract cannot drift from the code that enforces it.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Any

from pydantic import BaseModel, ValidationError

from packages.core.errors import (
    InternalError,
    InvalidInputError,
    OperationTimeoutError,
    SentinelError,
)

logger = logging.getLogger(__name__)


class ToolSpec[In: BaseModel, Out: BaseModel](BaseModel):
    """Everything the server needs to advertise and run one tool."""

    model_config = {"arbitrary_types_allowed": True}

    name: str
    description: str
    timeout_s: float
    input_model: type[In]
    output_model: type[Out]
    handler: Callable[[Any], Awaitable[BaseModel]]

    def input_schema(self) -> dict[str, Any]:
        return self.input_model.model_json_schema()

    def output_schema(self) -> dict[str, Any]:
        return self.output_model.model_json_schema()


REGISTRY: dict[str, ToolSpec[Any, Any]] = {}


def tool[In: BaseModel, Out: BaseModel](
    name: str,
    *,
    description: str,
    timeout_s: float,
    input_model: type[In],
    output_model: type[Out],
) -> Callable[[Callable[[In], Awaitable[Out]]], Callable[[In], Awaitable[Out]]]:
    """Register a tool. Every guarantee in this module applies to it from that moment."""
    if timeout_s <= 0:
        raise ValueError(f"{name}: timeout_s must be positive")
    if name in REGISTRY:
        raise ValueError(f"{name}: already registered")

    def decorate(handler: Callable[[In], Awaitable[Out]]) -> Callable[[In], Awaitable[Out]]:
        REGISTRY[name] = ToolSpec(
            name=name,
            description=description,
            timeout_s=timeout_s,
            input_model=input_model,
            output_model=output_model,
            handler=handler,
        )
        return handler

    return decorate


async def invoke(name: str, arguments: dict[str, Any] | None) -> dict[str, Any]:
    """Validate, run under a timeout, validate the result, and never leak an internal.

    Returns the output model dumped to a dict. Raises `SentinelError`, which the server
    renders into the structured envelope; nothing else escapes.
    """
    spec = REGISTRY.get(name)
    if spec is None:
        raise InvalidInputError(
            f"unknown tool {name!r}",
            hint=f"available tools are {', '.join(sorted(REGISTRY))}",
        )

    try:
        payload = spec.input_model.model_validate(arguments or {})
    except ValidationError as exc:
        raise InvalidInputError(
            f"{name}: input did not match the tool's schema",
            hint=_validation_hint(exc),
            detail=str(exc),
        ) from exc

    try:
        async with asyncio.timeout(spec.timeout_s):
            result = await spec.handler(payload)
    except TimeoutError as exc:
        raise OperationTimeoutError(
            f"{name} exceeded its {spec.timeout_s:g}s budget",
            hint="retry with a smaller input, or a narrower query",
        ) from exc
    except SentinelError:
        raise
    except Exception as exc:
        # The detail reaches the log, never the client. A stack trace in a tool response is
        # a disclosure, and the client can do nothing with it anyway.
        logger.exception("tool_failed", extra={"tool": name})
        raise InternalError(
            f"{name} failed",
            hint="check the server log for this request id; retrying is unlikely to help",
            detail=f"{type(exc).__name__}: {exc}",
        ) from exc

    try:
        dumped: dict[str, Any] = spec.output_model.model_validate(result).model_dump(mode="json")
        return dumped
    except ValidationError as exc:
        # A handler returning the wrong shape is our bug, not the caller's. Failing here
        # rather than shipping it keeps the advertised schema honest.
        logger.exception("tool_output_invalid", extra={"tool": name})
        raise InternalError(
            f"{name} produced a result that does not match its declared schema",
            hint="this is a server defect; the tool's output contract was violated",
            detail=str(exc),
        ) from exc


def _validation_hint(exc: ValidationError) -> str:
    """Turn Pydantic's report into one sentence that says what to change.

    `extra="forbid"` produces `extra_forbidden`, which is the most common caller mistake and
    the least self-explanatory message, so it gets named explicitly.
    """
    parts: list[str] = []
    for error in exc.errors()[:3]:
        location = ".".join(str(item) for item in error["loc"]) or "(root)"
        if error["type"] == "extra_forbidden":
            parts.append(f"remove unknown field {location!r}")
        elif error["type"] == "missing":
            parts.append(f"provide required field {location!r}")
        else:
            parts.append(f"{location}: {error['msg'].lower()}")
    return "; ".join(parts) if parts else "check the tool's input schema"
