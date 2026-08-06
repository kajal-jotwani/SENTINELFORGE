"""One error envelope, whoever raised.

FastAPI's 422 and Starlette's HTTPException have their own `{"detail": ...}` shape. Left
alone, a client parsing errors needs two parsers and the documented contract is true only
for the errors we raise ourselves.
"""

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from packages.core.errors import (
    ErrorCode,
    InternalError,
    InvalidInputError,
    NotFoundError,
    SentinelError,
)

from .middleware import error_response

logger = logging.getLogger("sentinelforge.api")


class ClientError(SentinelError):
    """A 4xx Starlette raised on its own — a 405, an unsupported media type.

    Same envelope as everything else, but it keeps the status it was raised with instead of
    being flattened into one of ours.
    """

    code = ErrorCode.INVALID_INPUT

    def __init__(self, message: str, *, hint: str, status_code: int) -> None:
        super().__init__(message, hint=hint)
        self.status_code = status_code


def register(app: FastAPI) -> None:
    @app.exception_handler(SentinelError)
    async def _sentinel(request: Request, exc: SentinelError) -> JSONResponse:
        logger.warning(exc.code.value, extra={"detail": exc.detail, "path": request.url.path})
        return error_response(exc)

    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0]
        field = ".".join(str(part) for part in first["loc"][1:]) or "body"
        return error_response(
            InvalidInputError(
                f"the request body is not valid: {first['msg']}",
                hint=f"check the {field!r} field against /docs",
            )
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        """Keeps the status. Rendering a 405 as a 500 reports a client's mistake as a server
        fault, in the logs and the metrics as well as in the response."""
        detail = str(exc.detail)
        if exc.status_code == 404:
            return error_response(
                NotFoundError(detail, hint="see /docs for the routes this service serves")
            )
        if exc.status_code >= 500:
            return error_response(
                InternalError(detail, hint="quote the request id when reporting this")
            )
        return error_response(
            ClientError(
                detail,
                hint="see /docs for the methods and shapes this route accepts",
                status_code=exc.status_code,
            )
        )

    @app.exception_handler(Exception)
    async def _unexpected(request: Request, exc: Exception) -> JSONResponse:
        # The trace goes to the log with the request id; the client gets the id only.
        logger.exception("unhandled", extra={"path": request.url.path})
        return error_response(
            InternalError(
                "the request could not be completed",
                hint="quote the request id when reporting this",
                detail=f"{type(exc).__name__}: {exc}",
            )
        )
