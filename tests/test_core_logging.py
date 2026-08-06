import json
import logging
from io import StringIO

from packages.core.logging import (
    JsonFormatter,
    bind_request_id,
    configure_logging,
    get_request_id,
    new_request_id,
)


def _capture(logger_name: str = "test") -> tuple[logging.Logger, StringIO]:
    stream = StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    logger = logging.getLogger(logger_name)
    logger.handlers.clear()
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger, stream


def test_output_is_valid_json_with_expected_fields() -> None:
    logger, stream = _capture("json-shape")
    logger.info("ingested document")

    payload = json.loads(stream.getvalue())
    assert payload["level"] == "INFO"
    assert payload["message"] == "ingested document"
    assert payload["logger"] == "json-shape"
    assert "ts" in payload


def test_request_id_is_attached_when_bound() -> None:
    logger, stream = _capture("with-id")
    bound = bind_request_id("abc123")
    logger.info("hello")

    payload = json.loads(stream.getvalue())
    assert payload["request_id"] == "abc123"
    assert bound == "abc123"
    assert get_request_id() == "abc123"


def test_extra_fields_are_merged_into_the_payload() -> None:
    logger, stream = _capture("extras")
    logger.info("sandbox run", extra={"exit_code": 0, "duration_ms": 42})

    payload = json.loads(stream.getvalue())
    assert payload["exit_code"] == 0
    assert payload["duration_ms"] == 42


def test_exception_is_serialised_not_raised() -> None:
    logger, stream = _capture("exc")
    try:
        raise ValueError("boom")
    except ValueError:
        logger.exception("failed")

    payload = json.loads(stream.getvalue())
    assert "ValueError: boom" in payload["exception"]


def test_new_request_id_is_unique() -> None:
    assert new_request_id() != new_request_id()


def test_configure_logging_installs_single_json_handler() -> None:
    configure_logging("DEBUG")
    root = logging.getLogger()
    assert len(root.handlers) == 1
    assert isinstance(root.handlers[0].formatter, JsonFormatter)
    assert root.level == logging.DEBUG
