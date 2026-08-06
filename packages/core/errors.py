"""Typed errors with two rendering targets.

The API and the MCP tool layer need different envelope shapes. Keeping one exception type
with two renderers stops the two shapes from drifting apart.

`detail` is for the log. It never appears in either envelope.
"""

from enum import StrEnum
from typing import Any


class ErrorCode(StrEnum):
    INVALID_INPUT = "INVALID_INPUT"
    NOT_FOUND = "NOT_FOUND"
    UNAUTHORIZED = "UNAUTHORIZED"
    RATE_LIMITED = "RATE_LIMITED"
    POLICY_VIOLATION = "POLICY_VIOLATION"
    APPROVAL_REQUIRED = "APPROVAL_REQUIRED"
    TIMEOUT = "TIMEOUT"
    MCP_UNAVAILABLE = "MCP_UNAVAILABLE"
    PROVIDER_UNAVAILABLE = "PROVIDER_UNAVAILABLE"
    INTERNAL = "INTERNAL"


class SentinelError(Exception):
    code: ErrorCode = ErrorCode.INTERNAL
    status_code: int = 500
    retryable: bool = False

    def __init__(
        self,
        message: str,
        *,
        hint: str,
        detail: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint
        self.detail = detail

    def api_envelope(self, request_id: str) -> dict[str, Any]:
        return {
            "error": {
                "code": self.code.value,
                "message": self.message,
                "hint": self.hint,
                "retryable": self.retryable,
                "request_id": request_id,
            }
        }

    def mcp_envelope(self) -> dict[str, Any]:
        return {
            "code": self.code.value,
            "message": self.message,
            "hint": self.hint,
            "retryable": self.retryable,
        }


class InvalidInputError(SentinelError):
    code = ErrorCode.INVALID_INPUT
    status_code = 400


class NotFoundError(SentinelError):
    code = ErrorCode.NOT_FOUND
    status_code = 404


class UnauthorizedError(SentinelError):
    code = ErrorCode.UNAUTHORIZED
    status_code = 401


class RateLimitedError(SentinelError):
    code = ErrorCode.RATE_LIMITED
    status_code = 429
    retryable = True


class PolicyViolationError(SentinelError):
    """A sandbox policy refused the action. Not retryable: retrying changes nothing."""

    code = ErrorCode.POLICY_VIOLATION
    status_code = 403


class ApprovalRequiredError(SentinelError):
    """A human approval token is missing, expired, consumed, or bound to a different subject."""

    code = ErrorCode.APPROVAL_REQUIRED
    status_code = 403


class OperationTimeoutError(SentinelError):
    """Named to avoid shadowing the builtin TimeoutError."""

    code = ErrorCode.TIMEOUT
    status_code = 504
    retryable = True


class McpUnavailableError(SentinelError):
    code = ErrorCode.MCP_UNAVAILABLE
    status_code = 503
    retryable = True


class ProviderUnavailableError(SentinelError):
    code = ErrorCode.PROVIDER_UNAVAILABLE
    status_code = 503
    retryable = True


class InternalError(SentinelError):
    code = ErrorCode.INTERNAL
    status_code = 500


_BY_CODE: dict[ErrorCode, type[SentinelError]] = {
    ErrorCode.INVALID_INPUT: InvalidInputError,
    ErrorCode.NOT_FOUND: NotFoundError,
    ErrorCode.UNAUTHORIZED: UnauthorizedError,
    ErrorCode.RATE_LIMITED: RateLimitedError,
    ErrorCode.POLICY_VIOLATION: PolicyViolationError,
    ErrorCode.APPROVAL_REQUIRED: ApprovalRequiredError,
    ErrorCode.TIMEOUT: OperationTimeoutError,
    ErrorCode.MCP_UNAVAILABLE: McpUnavailableError,
    ErrorCode.PROVIDER_UNAVAILABLE: ProviderUnavailableError,
    ErrorCode.INTERNAL: InternalError,
}


def error_from_envelope(envelope: dict[str, Any], *, fallback: str) -> SentinelError:
    """Rebuild the exception a `{code, message, hint, retryable}` envelope describes.

    The MCP tool layer already produced a typed failure. Rebuilding it on the client side
    keeps one error vocabulary across the process boundary, instead of flattening every
    tool failure into a 500 the moment it crosses stdio.
    """
    try:
        code = ErrorCode(str(envelope.get("code", "")))
    except ValueError:
        code = ErrorCode.INTERNAL
    return _BY_CODE[code](
        str(envelope.get("message") or fallback),
        hint=str(envelope.get("hint") or "check the server log for this request id"),
    )
