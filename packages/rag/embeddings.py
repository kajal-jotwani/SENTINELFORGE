"""Local embedding backends.

There is no remote embedding path in this package. That is what "local embeddings by
default" has to mean if the privacy claim is going to survive inspection: not a default
that can be switched, but an absence of the alternative. The Ollama backend is local in the
same sense — `OLLAMA_BASE_URL` is validated as loopback in config.py, so it cannot be
pointed at a third party by editing one environment variable.

Vectors are L2-normalised float32 so that cosine similarity is a plain dot product and the
retrieval hot path is one numpy matmul (see store.py).
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np
import numpy.typing as npt

from packages.core.config import Settings
from packages.core.errors import ProviderUnavailableError

Vector = npt.NDArray[np.float32]
"""A single embedding, shape (dim,)."""

Vectors = npt.NDArray[np.float32]
"""A batch of embeddings, shape (n, dim)."""


class EmbeddingBackend(Protocol):
    name: str
    dim: int

    def embed(self, texts: Sequence[str]) -> Vectors: ...


def l2_normalise(vectors: Vectors) -> Vectors:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    # A zero vector has no direction. Leaving its norm at 1 returns it unchanged instead of
    # producing NaN, which would silently poison every dot product it later takes part in.
    norms[norms == 0] = 1.0
    return np.asarray(vectors / norms, dtype=np.float32)


class Model2VecBackend:
    """potion-base-8M via model2vec: static embeddings, numpy-only inference, no torch.

    Torch is what makes a 512 MB instance impossible, so the backend that ships is the one
    that does not need it. The trade-off is real: static embeddings are weaker than a
    transformer bi-encoder on paraphrase. That is measured in eval/, not asserted here.
    """

    name = "model2vec"

    def __init__(self, source: str) -> None:
        from model2vec import StaticModel

        try:
            model = StaticModel.from_pretrained(source)
        except Exception as exc:
            raise ProviderUnavailableError(
                f"could not load the embedding model from {source!r}",
                hint=(
                    "set EMBEDDING_MODEL_PATH to a directory produced by "
                    "StaticModel.save_pretrained, or allow network access to fetch "
                    "EMBEDDING_MODEL once"
                ),
                detail=str(exc),
            ) from exc

        self._model = model
        self.dim = int(model.dim)

    def embed(self, texts: Sequence[str]) -> Vectors:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        # model2vec forks joblib workers above its multiprocessing threshold. On a 512 MB
        # instance one oversized batch would be an OOM rather than a speedup.
        raw = np.asarray(
            self._model.encode(list(texts), use_multiprocessing=False), dtype=np.float32
        )
        return l2_normalise(np.atleast_2d(raw))


class OllamaEmbeddingBackend:
    """nomic-embed-text through a local Ollama daemon.

    Still local — a loopback daemon, never a third party — so it is a quality upgrade for
    machines that have Ollama rather than a privacy trade-off.
    """

    name = "ollama"

    def __init__(self, base_url: str, model: str) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        # Probe rather than hardcode: `dim` is the width the Store is sized from, and a
        # declared constant that disagrees with the daemon surfaces later as a matmul shape
        # error that names the index instead of the model.
        self.dim = len(self._request([" "])[0])

    def _request(self, texts: Sequence[str]) -> list[list[float]]:
        import httpx

        try:
            with httpx.Client(timeout=30.0) as client:
                response = client.post(
                    f"{self._base_url}/api/embed",
                    json={"model": self._model, "input": list(texts)},
                )
                response.raise_for_status()
                embeddings = response.json()["embeddings"]
        except (httpx.HTTPError, KeyError, ValueError, IndexError) as exc:
            raise ProviderUnavailableError(
                f"the Ollama daemon at {self._base_url} did not return embeddings",
                hint=(
                    f"start Ollama and run `ollama pull {self._model}`, "
                    "or set EMBEDDING_BACKEND=model2vec"
                ),
                detail=str(exc),
            ) from exc

        if not embeddings:
            raise ProviderUnavailableError(
                f"the Ollama daemon at {self._base_url} returned no embeddings",
                hint=f"check that `ollama pull {self._model}` has completed",
            )
        return [[float(value) for value in row] for row in embeddings]

    def embed(self, texts: Sequence[str]) -> Vectors:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return l2_normalise(np.asarray(self._request(texts), dtype=np.float32))


def build_backend(settings: Settings) -> EmbeddingBackend:
    """Construct the configured backend, refusing a remote fetch under OFFLINE."""
    if settings.embedding_backend == "ollama":
        return OllamaEmbeddingBackend(settings.ollama_base_url, settings.ollama_embedding_model)

    source = settings.embedding_model_path or settings.embedding_model
    if settings.offline and not Path(source).is_dir():
        raise ProviderUnavailableError(
            f"OFFLINE=1 forbids fetching the embedding model {source!r}",
            hint=(
                "point EMBEDDING_MODEL_PATH at a directory containing the downloaded "
                "model, or set OFFLINE=0 to allow a one-time download"
            ),
        )
    return Model2VecBackend(source)
