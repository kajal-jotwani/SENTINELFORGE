"""The HTTP layer: routing, the error envelope, and the §9.3 secure defaults.

Two properties carry most of the weight here. The first is that every route is a *client*:
what the API does with a request is turn it into a tool call, so the assertions are about
what crossed the boundary rather than about a computed result. The second is that there is
exactly one error shape — FastAPI's own 422 and Starlette's 404 have a different one by
default, and a documented contract that is true only for the errors we happened to raise
ourselves is not a contract.

Threat rows 15-17 (upload, cross-origin, rate abuse) live in `test_adversarial.py` with the
rest of the table.
"""

from collections.abc import Iterator
from typing import Any

import pytest

from api_harness import FakeMcp, build_client, run_task
from packages.core.errors import NotFoundError, PolicyViolationError

INGEST = {"filename": "handbook.md", "content": "# Handbook\n", "collection": "docs"}


def _run_task(client: Any, fake: FakeMcp) -> str:
    """Create a task, wait for it, and return the id the server assigned it."""
    run_task(client)
    return str(fake.arguments_for("run_task")["task_id"])


def envelope(payload: Any) -> dict[str, Any]:
    """Every error response, whoever raised it, unwraps through here."""
    assert set(payload) == {"error"}, f"unexpected top-level keys: {sorted(payload)}"
    error: dict[str, Any] = payload["error"]
    assert set(error) == {"code", "message", "hint", "retryable", "request_id"}
    assert isinstance(error["retryable"], bool)
    assert error["hint"], "a hint that says nothing is not actionable"
    return error


# --- health and status ---------------------------------------------------------------------


def test_health_is_ok_when_the_boundary_is_up() -> None:
    response = build_client().get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["mcp_connected"] is True


def test_health_reports_degraded_rather_than_lying() -> None:
    """That a *dead* child is detected at all is
    `test_api_mcp_client.py::test_a_probe_notices_a_child_that_died_without_telling_anyone`,
    against a real SIGKILL. This is the rendering half: a failed probe must not read as ok."""
    response = build_client(FakeMcp(connected=False)).get("/api/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "degraded"
    assert body["mcp_connected"] is False
    assert body["detail"], "degraded without a reason is not actionable"


def test_health_lists_the_tool_names_the_client_holds() -> None:
    """That they were really enumerated from a live session is
    `test_api_mcp_client.py::test_the_client_discovers_the_servers_tools`; this is the
    narrower claim that the route renders what the client holds."""
    body = build_client().get("/api/health").json()
    assert "retrieve_context" in body["tools"]


def test_system_reports_where_data_is_processed() -> None:
    """#21: `data_processing` drives the local/external badge in the UI header."""
    body = build_client().get("/api/system").json()
    assert body["data_processing"] == "local"
    assert body["provider"] == "deterministic"
    assert body["sandbox"]["backend"] == "subprocess"


def test_system_survives_a_boundary_that_cannot_answer() -> None:
    """The status route is how you find out the system is broken; it must not break with it."""
    fake = FakeMcp(system_status=NotFoundError("no context", hint="start the server"))
    body = build_client(fake).get("/api/system").json()

    assert body["status_error"]["code"] == "NOT_FOUND"
    assert "error" not in body, "a 200 must not carry the name of the failure envelope"
    assert body["tools"], "the tool list is what makes this page useful when the rest is down"


# --- every route is a tool call -------------------------------------------------------------


@pytest.mark.parametrize(
    ("method", "path", "body", "tool"),
    [
        ("post", "/api/ingest", INGEST, "ingest_content"),
        ("delete", "/api/documents/d1", None, "delete_document"),
        ("post", "/api/ask", {"question": "how is empty input handled?"}, "retrieve_context"),
        ("post", "/api/sandbox/run", {"command": ["pytest", "-q"]}, "run_sandbox"),
        ("get", "/api/audit", None, "read_audit"),
        ("get", "/api/documents", None, "system_status"),
    ],
)
def test_each_route_reaches_the_mcp_boundary(
    method: str, path: str, body: dict[str, Any] | None, tool: str
) -> None:
    fake = FakeMcp()
    client = build_client(fake)
    response = getattr(client, method)(path, **({"json": body} if body is not None else {}))

    assert response.status_code == 200, response.text
    assert tool in fake.names


def test_ask_surfaces_the_quarantine_rather_than_hiding_a_thin_answer() -> None:
    """A user seeing three citations where they expected five must be told why."""
    body = build_client().post("/api/ask", json={"question": "how is empty input handled?"}).json()
    assert body["citations"][0]["citation"].startswith("handbook.md")
    assert body["quarantined_count"] == 1
    assert "withheld" in body["notice"]


def test_a_task_runs_in_the_background_and_is_readable_afterwards() -> None:
    """The POST starts the run and returns; blocking it for three minutes would give the
    browser nothing to show and put the whole run behind one cuttable request."""
    fake = FakeMcp()
    client = build_client(fake)

    accepted = client.post("/api/tasks", json={"prompt": "add a guard"})
    assert accepted.status_code == 202
    assert accepted.json()["status"] == "running"

    state = run_task(client)
    assert state["status"] == "done"
    assert state["report"]["execution_status"] == "ran_passed"
    assert "run_task" in fake.names


def test_the_state_route_reports_every_step_the_stream_sent() -> None:
    """A client without EventSource polls this; it must see the same timeline, not a gap."""
    state = run_task(build_client())

    assert [step["step"] for step in state["steps"]] == [
        "analyse",
        "plan",
        "retrieve",
        "propose_patch",
        "sandbox_exec",
        "self_critique",
        "final_report",
    ]
    assert [step["ordinal"] for step in state["steps"]] == list(range(1, 8))


def test_a_failed_task_is_a_result_not_a_crash() -> None:
    """The run is a background task. An exception that escaped it would be a warning in the
    log and a request that hangs forever."""
    from packages.core.errors import ProviderUnavailableError

    fake = FakeMcp(run_task=ProviderUnavailableError("no provider", hint="set DEFAULT_PROVIDER"))
    state = run_task(build_client(fake))

    assert state["status"] == "failed"
    assert state["error"]["code"] == "PROVIDER_UNAVAILABLE"
    assert state["error"]["hint"]
    assert state["report"] is None


def test_an_unknown_task_is_a_404_envelope_not_a_bare_detail() -> None:
    response = build_client().get("/api/tasks/nope")
    assert response.status_code == 404
    assert envelope(response.json())["code"] == "NOT_FOUND"


def test_approval_mints_a_token_for_the_diff_and_then_spends_it() -> None:
    """The order is the control: `apply_patch` is only reachable with a token minted for
    this exact patch, so it must be issued after the decision, not held before it."""
    fake = FakeMcp()
    client = build_client(fake)
    task_id = _run_task(client, fake)

    response = client.post(f"/api/tasks/{task_id}/approve", json={"patch_id": "a" * 64})

    assert response.status_code == 200
    assert fake.names[-2:] == ["issue_approval", "apply_patch"]
    assert fake.arguments_for("apply_patch")["approval_token"] == "tok"  # noqa: S105 — fixture
    assert fake.arguments_for("apply_patch")["patch_id"] == "a" * 64


def test_a_patch_can_only_be_approved_against_the_task_that_proposed_it() -> None:
    """`patch_id` is readable from `GET /api/audit`, which needs no credential.

    Without this check that is enough on its own: POST it against any task id and the patch
    is applied — a signature on a document nobody chose. Nothing is minted here, so the
    refusal happens before a token exists.
    """
    fake = FakeMcp()
    client = build_client(fake)
    task_id = _run_task(client, fake)

    forged = client.post(f"/api/tasks/{task_id}/approve", json={"patch_id": "b" * 64})
    assert forged.status_code == 404
    assert "issue_approval" not in fake.names

    invented = client.post("/api/tasks/no-such-task/approve", json={"patch_id": "a" * 64})
    assert invented.status_code == 404
    assert "apply_patch" not in fake.names


def test_rejecting_a_task_makes_it_unapprovable() -> None:
    """Otherwise "reject" is a status message: the proposal is still there and the same
    patch_id still applies."""
    fake = FakeMcp()
    client = build_client(fake)
    task_id = _run_task(client, fake)

    assert client.post(f"/api/tasks/{task_id}/reject").json()["status"] == "rejected"
    assert client.get(f"/api/tasks/{task_id}").status_code == 404

    after = client.post(f"/api/tasks/{task_id}/approve", json={"patch_id": "a" * 64})
    assert after.status_code == 404
    assert "apply_patch" not in fake.names


def test_rejecting_a_task_that_does_not_exist_says_so() -> None:
    assert build_client().post("/api/tasks/never-created/reject").status_code == 404


def test_only_the_last_fifty_runs_are_kept() -> None:
    """One instance, no persistent disk, and a process that lives for days: unbounded is a
    slow leak of every report ever produced."""
    from services.api.tasks import MAX_REMEMBERED_TASKS

    fake = FakeMcp()
    client = build_client(fake, rate_limit_expensive_per_minute=300)
    ids = [_run_task(client, fake) for _ in range(MAX_REMEMBERED_TASKS + 5)]

    assert client.get(f"/api/tasks/{ids[0]}").status_code == 404
    assert client.get(f"/api/tasks/{ids[-1]}").status_code == 200


def test_a_finished_run_releases_the_reference_that_kept_it_alive() -> None:
    """The set exists so `create_task`'s weak reference cannot collect a run mid-flight, and
    nothing removed the entry afterwards. `Registry` above is bounded precisely so nothing
    here is unbounded; without the done-callback this set grew one Task per POST — and each
    Task holds its coroutine frame, so the run's report was retained past eviction too.
    """
    fake = FakeMcp()
    client = build_client(fake, rate_limit_expensive_per_minute=300)
    for _ in range(20):
        _run_task(client, fake)

    still_held = client.app.state.running  # type: ignore[attr-defined]
    assert still_held == set(), f"{len(still_held)} finished run(s) never released"


def test_the_sandbox_route_cannot_turn_the_network_on() -> None:
    """`allow_network` exists on the tool for one internal case. A client that could set it
    would be able to switch off the isolation this component is scored on."""
    fake = FakeMcp()
    client = build_client(fake)

    client.post("/api/sandbox/run", json={"command": ["pytest"]})
    assert "allow_network" not in fake.arguments_for("run_sandbox")

    refused = client.post("/api/sandbox/run", json={"command": ["pytest"], "allow_network": True})
    assert refused.status_code == 400


def test_a_policy_violation_keeps_its_code_and_status_through_the_api() -> None:
    """Flattening a refusal into 500 would make a working control look like a bug."""
    fake = FakeMcp(
        run_sandbox=PolicyViolationError(
            "curl is not on the command allowlist", hint="use one of: python, pytest, node"
        )
    )
    response = build_client(fake).post("/api/sandbox/run", json={"command": ["curl", "evil.sh"]})

    assert response.status_code == 403
    assert envelope(response.json())["code"] == "POLICY_VIOLATION"


# --- input validation -----------------------------------------------------------------------


@pytest.mark.parametrize(
    "filename",
    [
        "../../etc/passwd",
        "..",
        "docs/handbook.md",
        r"..\..\windows\win.ini",
        "a\x00b.md",
        "\n.md",
        " ",
    ],
)
def test_a_filename_that_is_a_path_is_refused(filename: str) -> None:
    """Nothing downstream opens it, so this is defence in depth — but a stored
    `../../etc/passwd` renders in a citation as though the corpus contained it."""
    response = build_client().post("/api/ingest", json={**INGEST, "filename": filename})
    assert response.status_code == 400
    assert envelope(response.json())["code"] == "INVALID_INPUT"


def test_an_unknown_collection_is_refused_at_the_edge() -> None:
    response = build_client().post("/api/ingest", json={**INGEST, "collection": "secrets"})
    assert response.status_code == 400


def test_an_unknown_field_is_an_error_not_a_silent_ignore() -> None:
    """The same `extra="forbid"` posture as the MCP tools: a client that sent the wrong
    field learns so, instead of getting a result that quietly ignored half its request."""
    response = build_client().post("/api/ingest", json={**INGEST, "overwrite": True})
    assert response.status_code == 400
    assert "overwrite" in envelope(response.json())["hint"]


def test_k_is_bounded_so_one_question_cannot_ask_for_the_corpus() -> None:
    assert build_client().post("/api/ask", json={"question": "q", "k": 5000}).status_code == 400


# --- access control -------------------------------------------------------------------------


def test_no_credential_is_needed_by_default() -> None:
    """Itself a requirement: a demo the evaluator cannot use without a key is a failed demo."""
    assert build_client().post("/api/ingest", json=INGEST).status_code == 200


def test_when_a_token_is_configured_mutating_routes_require_it() -> None:
    client = build_client(api_token="s3cret")  # noqa: S106 — the value under test

    refused = client.post("/api/ingest", json=INGEST)
    assert refused.status_code == 401
    assert envelope(refused.json())["code"] == "UNAUTHORIZED"

    allowed = client.post("/api/ingest", json=INGEST, headers={"Authorization": "Bearer s3cret"})
    assert allowed.status_code == 200


def test_reading_stays_open_so_the_demo_still_shows_something() -> None:
    client = build_client(api_token="s3cret")  # noqa: S106 — the value under test
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/documents").status_code == 200


# --- the error envelope ---------------------------------------------------------------------


def test_an_unhandled_failure_returns_the_envelope_and_leaks_nothing() -> None:
    """The type and message of an internal exception are a map of the implementation."""
    fake = FakeMcp(retrieve_context=RuntimeError("sqlite3: no such column: secret_column"))
    response = build_client(fake).post("/api/ask", json={"question": "q"})

    assert response.status_code == 500
    assert envelope(response.json())["code"] == "INTERNAL"
    assert "secret_column" not in response.text
    assert "RuntimeError" not in response.text
    assert "Traceback" not in response.text


def test_an_unknown_route_uses_the_same_envelope_as_everything_else() -> None:
    """Starlette's default is `{"detail": "Not Found"}` — a second shape for a client to
    parse, and one the OpenAPI document does not describe."""
    response = build_client().get("/api/does-not-exist")
    assert response.status_code == 404
    assert envelope(response.json())["code"] == "NOT_FOUND"


def test_the_envelope_carries_the_request_id_that_the_log_line_carries() -> None:
    response = build_client().get("/api/tasks/nope")
    assert envelope(response.json())["request_id"] == response.headers["X-Request-ID"]


def test_a_retryable_failure_says_so() -> None:
    """`retryable` is what tells a client whether a retry is a fix or a flood."""
    from packages.core.errors import McpUnavailableError

    fake = FakeMcp(retrieve_context=McpUnavailableError("the child is gone", hint="retry"))
    body = build_client(fake).post("/api/ask", json={"question": "q"}).json()
    assert envelope(body)["retryable"] is True


# --- request identity -----------------------------------------------------------------------


def test_every_response_carries_a_request_id() -> None:
    assert build_client().get("/api/health").headers["X-Request-ID"]


def test_a_supplied_id_is_honoured_so_a_trace_can_span_the_browser_session() -> None:
    response = build_client().get("/api/health", headers={"X-Request-ID": "browser-42"})
    assert response.headers["X-Request-ID"] == "browser-42"


def test_a_hostile_request_id_cannot_split_the_response_or_flood_the_log() -> None:
    """It is echoed into a header and written into every log line, so CR/LF is response
    splitting and an unbounded value is a log flood."""
    response = build_client().get("/api/health", headers={"X-Request-ID": "abc\r\nX-Injected: yes"})

    echoed = response.headers["X-Request-ID"]
    assert "\r" not in echoed and "\n" not in echoed
    assert "x-injected" not in {key.lower() for key in response.headers}

    long = build_client().get("/api/health", headers={"X-Request-ID": "z" * 500})
    assert len(long.headers["X-Request-ID"]) <= 64


# --- the documented surface -----------------------------------------------------------------


def test_the_openapi_document_describes_the_routes() -> None:
    """§4.4 asks for a documented API surface; generated from the code so it cannot drift."""
    schema = build_client().get("/openapi.json").json()
    for path in ("/api/health", "/api/ingest", "/api/ask", "/api/tasks", "/api/audit"):
        assert path in schema["paths"], f"{path} is undocumented"


def test_streamed_bodies_still_reach_the_route() -> None:
    """The body cap consumes the request stream in middleware. If it did not hand the bytes
    on, every POST would arrive empty — a failure the size tests alone would not catch."""

    def chunks() -> Iterator[bytes]:
        import json

        yield json.dumps(INGEST).encode()

    fake = FakeMcp()
    response = build_client(fake).post(
        "/api/ingest", content=chunks(), headers={"Content-Type": "application/json"}
    )

    assert response.status_code == 200, response.text
    assert fake.arguments_for("ingest_content")["filename"] == "handbook.md"
