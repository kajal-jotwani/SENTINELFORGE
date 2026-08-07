"""The API's public schema, and the two ways it can quietly become a lie.

`services/api/models.py` restates the MCP tool outputs rather than importing them, because
the API may not reach into the server. A restatement drifts. These tests compare the two
against the live registry — something only a test can do, since it is allowed to import both
sides — and check that the OpenAPI document the web client generates its types from is the
one this code actually produces.
"""

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

import packages.mcp_server  # noqa: F401 — importing registers every tool
from packages.mcp_server.registry import REGISTRY
from services.api import models
from services.api.main import create_app

REPO_ROOT = Path(__file__).resolve().parent.parent
OPENAPI_PATH = REPO_ROOT / "apps" / "web" / "openapi.json"

# Each API response model and the tool whose output it restates. A field the tool stopped
# sending, or renamed, has to fail here rather than reach the browser as `undefined`.
RESTATEMENTS: list[tuple[type[BaseModel], str]] = [
    (models.Ingested, "ingest_content"),
    (models.Deleted, "delete_document"),
    (models.SandboxRun, "run_sandbox"),
    (models.Applied, "apply_patch"),
    (models.AuditTrail, "read_audit"),
    (models.Document, "system_status"),
    (models.TaskReport, "run_task"),
]


def _fields(model: type[BaseModel]) -> set[str]:
    return set(model.model_fields)


@pytest.mark.parametrize(
    ("model", "tool"), RESTATEMENTS, ids=lambda value: getattr(value, "__name__", value)
)
def test_every_restated_response_matches_the_tool_it_restates(
    model: type[BaseModel], tool: str
) -> None:
    """Field-for-field, not "close enough"."""
    spec = REGISTRY[tool]
    produced = _fields(spec.output_model)

    # Three shapes the route reshapes on purpose, so the comparison targets what it wraps.
    if model is models.Document:
        produced = _fields(_nested(spec.output_model, "documents"))
    elif model is models.TaskReport:
        produced = _fields(_nested(spec.output_model, "report"))

    missing = _fields(model) - produced
    assert not missing, f"{model.__name__} claims fields {tool} does not send: {sorted(missing)}"


def test_the_answer_model_matches_a_retrieved_chunk() -> None:
    """`/api/ask` renames `results` to `citations`; the element type is still the tool's."""
    chunk = _nested(REGISTRY["retrieve_context"].output_model, "results")
    assert _fields(models.Citation) == _fields(chunk)


def test_the_system_model_covers_the_whole_status_tool() -> None:
    """The System screen is the page that describes the system. A field the tool added and
    this model never learned about is invisible there, which is the one place it must not be."""
    produced = _fields(REGISTRY["system_status"].output_model)
    declared = _fields(models.System)

    missing = produced - declared
    assert not missing, f"system_status sends fields the System screen cannot show: {missing}"


def test_the_health_model_is_not_a_restatement() -> None:
    """It is the API's own: it reports on the boundary, which no tool behind it can see."""
    assert "mcp_connected" in _fields(models.Health)
    assert not any(name == "health" for name in REGISTRY)


# --- the document the client generates from --------------------------------------------------


def test_the_committed_openapi_document_is_the_one_this_code_produces() -> None:
    """`apps/web/src/types/schema.d.ts` is generated from this file.

    Committing it is what lets the web build run without a live server, and regenerating it
    here is what stops it becoming a snapshot of an API that no longer exists.
    """
    assert OPENAPI_PATH.exists(), "run `make openapi`"
    current = json.loads(OPENAPI_PATH.read_text())
    assert current == create_app().openapi(), "the schema has drifted — run `make openapi`"


def test_every_route_documents_a_typed_response() -> None:
    """`dict[str, Any]` generates `unknown` on the client, which is a type in name only.

    Read from whichever success status the route declares — `POST /api/tasks` answers 202,
    and a check that only looked at 200 would pass it as "nothing to see".
    """
    schema = create_app().openapi()
    untyped = []
    for path, operations in schema["paths"].items():
        for method, operation in operations.items():
            success = next((code for code in operation["responses"] if code.startswith("2")), None)
            assert success, f"{method.upper()} {path} documents no success response"
            content = operation["responses"][success].get("content", {})
            if "text/event-stream" in content:
                continue  # a stream is not one JSON body; test_api_events.py covers its frames
            declared = content.get("application/json", {}).get("schema", {})
            if not declared.get("$ref") and declared.get("type") != "array":
                untyped.append(f"{method.upper()} {path}")
    assert not untyped, f"routes with no response model: {untyped}"


def test_the_event_stream_is_documented_as_a_stream() -> None:
    """Otherwise the generated client types it as JSON and a consumer parses the first
    frame as the whole body."""
    schema = create_app().openapi()
    responses = schema["paths"]["/api/tasks/{task_id}/events"]["get"]["responses"]
    assert "text/event-stream" in responses["200"]["content"]


def test_every_error_response_is_the_documented_envelope() -> None:
    """One shape, and the document says so — otherwise the client writes its own guess."""
    from services.api.errors import ClientError

    assert set(models.ErrorBody.model_fields) <= {"code", "message", "hint", "retryable"}
    assert ClientError("m", hint="h", status_code=405).api_envelope("r")["error"].keys() == {
        "code",
        "message",
        "hint",
        "retryable",
        "request_id",
    }


def _nested(model: type[BaseModel], field: str) -> type[BaseModel]:
    """The model of `field`, unwrapping a list if that is what it is."""
    annotation: Any = model.model_fields[field].annotation
    inner = getattr(annotation, "__args__", (annotation,))[0]
    assert isinstance(inner, type) and issubclass(inner, BaseModel), f"{field} is not a model"
    return inner
