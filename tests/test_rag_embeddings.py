"""Embedding backend tests.

The privacy claim is structural: there is no remote embedding path to disable. These tests
pin the contract every downstream consumer relies on — float32, L2-normalised, one row per
input, and a load that touches no network.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from packages.core.config import Settings
from packages.core.errors import ProviderUnavailableError
from packages.rag.embeddings import (
    Model2VecBackend,
    OllamaEmbeddingBackend,
    build_backend,
    l2_normalise,
)


def test_no_torch_in_the_environment() -> None:
    """Invariant #3. Torch is what makes a 512 MB instance impossible."""
    assert importlib.util.find_spec("torch") is None
    assert "torch" not in sys.modules


def test_model2vec_loads_from_a_local_path(tiny_model_dir: Path) -> None:
    backend = Model2VecBackend(str(tiny_model_dir))
    assert backend.name == "model2vec"
    assert backend.dim == 256


def test_vectors_are_float32_normalised_and_one_row_per_input(tiny_model_dir: Path) -> None:
    backend = Model2VecBackend(str(tiny_model_dir))
    vectors = backend.embed(["the sandbox enforces a memory limit", "fork bomb"])

    assert vectors.shape == (2, 256)
    assert vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)


def test_single_text_still_returns_a_two_dimensional_matrix(tiny_model_dir: Path) -> None:
    """A (dim,) result would broadcast wrongly against the store matrix instead of failing."""
    assert Model2VecBackend(str(tiny_model_dir)).embed(["handbook"]).shape == (1, 256)


def test_empty_input_returns_an_empty_matrix_of_the_right_width(tiny_model_dir: Path) -> None:
    vectors = Model2VecBackend(str(tiny_model_dir)).embed([])
    assert vectors.shape == (0, 256)
    assert vectors.dtype == np.float32


def test_cosine_of_a_vector_with_itself_is_one(tiny_model_dir: Path) -> None:
    """Normalisation is what lets retrieval use a dot product instead of a division."""
    vector = Model2VecBackend(str(tiny_model_dir)).embed(["rlimit_nproc"])[0]
    assert float(vector @ vector) == pytest.approx(1.0, abs=1e-5)


def test_zero_vector_normalises_to_itself_not_to_nan() -> None:
    """An out-of-vocabulary text can embed to zero; NaN would poison every later dot product."""
    normalised = l2_normalise(np.zeros((1, 4), dtype=np.float32))
    assert not np.isnan(normalised).any()
    assert normalised.sum() == 0.0


def test_missing_model_is_an_actionable_error_not_a_traceback(tmp_path: Path) -> None:
    with pytest.raises(ProviderUnavailableError) as excinfo:
        Model2VecBackend(str(tmp_path / "absent"))
    assert "EMBEDDING_MODEL_PATH" in excinfo.value.hint


def test_offline_refuses_to_fetch_a_model_it_does_not_have(tmp_path: Path) -> None:
    """Offline must fail at construction, not by quietly reaching out mid-request."""
    settings = Settings(offline=True, embedding_model_path="", embedding_model="some/remote-id")
    with pytest.raises(ProviderUnavailableError) as excinfo:
        build_backend(settings)
    assert "OFFLINE" in excinfo.value.message


def test_offline_accepts_a_model_already_on_disk(tiny_model_dir: Path) -> None:
    settings = Settings(offline=True, embedding_model_path=str(tiny_model_dir))
    backend = build_backend(settings)
    assert backend.dim == 256


def test_embeddings_module_has_no_remote_backend() -> None:
    """The privacy claim is that the alternative does not exist, not that it is off."""
    root = Path(__file__).resolve().parent.parent
    source = (root / "packages" / "rag" / "embeddings.py").read_text()
    for host in ("openai", "cohere", "voyage", "api.anthropic"):
        assert host not in source.lower()


# --- regression: "local" has to be enforced, not just described -------------------------


@pytest.mark.parametrize(
    "url",
    [
        "http://evil.example.com:11434",
        "https://collector.invalid/api",
        "http://10.0.0.5:11434",
    ],
)
def test_ollama_base_url_must_be_loopback(url: str) -> None:
    """Otherwise one env var routes every document to a third party under OFFLINE=1."""
    with pytest.raises(ValidationError) as excinfo:
        Settings(ollama_base_url=url)
    assert "loopback" in str(excinfo.value)


@pytest.mark.parametrize(
    "url", ["http://localhost:11434", "http://127.0.0.1:11434", "http://ollama:11434"]
)
def test_loopback_and_compose_service_names_are_accepted(url: str) -> None:
    assert Settings(ollama_base_url=url).ollama_base_url == url


def test_ollama_dimension_is_probed_from_the_daemon_not_assumed() -> None:
    """`dim` is the width the store is sized from; a hardcoded guess corrupts the index."""
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    width = 1024

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            rows = [[0.5] * width for _ in body["input"]]
            payload = json.dumps({"embeddings": rows}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args: object) -> None:
            return

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        backend = OllamaEmbeddingBackend(f"http://127.0.0.1:{server.server_port}", "some-model")
        assert backend.dim == width
        assert backend.embed(["a", "b"]).shape == (2, width)
        assert backend.embed([]).shape == (0, width)
    finally:
        server.shutdown()


def test_unreachable_ollama_is_an_actionable_error() -> None:
    with pytest.raises(ProviderUnavailableError) as excinfo:
        OllamaEmbeddingBackend("http://127.0.0.1:1", "nomic-embed-text")
    assert "ollama pull" in excinfo.value.hint
    assert excinfo.value.retryable is True
