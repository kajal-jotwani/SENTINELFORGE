"""A cold start with no network reachable, which is what the deployment actually does.

§12.3 requires that a fresh instance serves the workflow without fetching anything. The
image bakes the embedding weights for that reason, and `OFFLINE=1` refuses to fetch any —
so the failure mode is a service that starts, reports healthy, and answers every question
with PROVIDER_UNAVAILABLE. That is invisible to a build that succeeded.

This does not build an image. It does the part that catches the bug: an empty database, a
pre-baked model directory, and `socket` broken so any outbound call raises rather than
quietly succeeding on a machine that happens to have a network.
"""

import socket
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient

from packages.core.config import Provider, Settings
from services.api.main import create_app

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Outbound TCP raises. Loopback is left alone: the MCP child is a subprocess over
    stdio, but the test client and anything else in-process still need a socket to exist."""
    real = socket.socket.connect

    def refuse(self: socket.socket, address: Any) -> None:
        host = address[0] if isinstance(address, tuple) else address
        if host not in {"127.0.0.1", "::1", "localhost"}:
            raise OSError(f"network is unreachable (test): {host}")
        real(self, address)

    monkeypatch.setattr(socket.socket, "connect", refuse)
    yield


def test_a_cold_instance_serves_the_workflow_with_nothing_to_fetch(
    tmp_path: Path, tiny_model_dir: Path, no_network: None
) -> None:
    """The acceptance criterion, minus the container: empty disk, baked weights, no egress.

    `tiny_model_dir` stands in for the weights the Dockerfile bakes. What is under test is
    that nothing on the startup path *reaches* for anything — retrieval quality is what
    eval/ measures, against the real model.
    """
    settings = Settings(
        _env_file=None,
        db_path=str(tmp_path / "cold.db"),
        embedding_model_path=str(tiny_model_dir),
        default_provider=Provider.DETERMINISTIC,
        offline=True,
        repo_path=str(REPO_ROOT / "sample_data" / "repo"),
    )
    assert not (tmp_path / "cold.db").exists(), "the point is that there is no index yet"

    with TestClient(create_app(settings)) as client:
        health = client.get("/api/health").json()
        assert health["status"] == "ok", health["detail"]

        # Seeded from sample_data at startup, so an incognito visitor lands on a system with
        # something in it rather than an empty box and a file picker.
        documents = client.get("/api/documents").json()
        assert documents["totals"]["documents"] > 5
        assert documents["totals"]["embedded_chunks"] > 0

        answer = client.post("/api/ask", json={"question": "how is empty input handled?"}).json()
        assert answer["citations"], "a cold instance answered nothing"

        run = client.post("/api/sandbox/run", json={"command": ["pytest", "-q"]}).json()
        assert run["status"] == "ran_passed", run["stderr"][:400]

    assert (tmp_path / "cold.db").exists(), "the index was never written"


def test_offline_refuses_to_fetch_weights_rather_than_starting_without_them(
    tmp_path: Path, no_network: None
) -> None:
    """The error an operator gets when the image did not bake a model.

    It has to name the fix, because the symptom — a healthy service that cannot answer — is
    nothing like the cause.
    """
    settings = Settings(
        _env_file=None,
        db_path=str(tmp_path / "empty.db"),
        embedding_model_path="",
        default_provider=Provider.DETERMINISTIC,
        offline=True,
    )
    with TestClient(create_app(settings)) as client:
        body = client.get("/api/system").json()

    assert body["status_error"]["code"] == "PROVIDER_UNAVAILABLE"
    assert "EMBEDDING_MODEL_PATH" in body["status_error"]["hint"]
