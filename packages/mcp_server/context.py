"""The server's own domain objects, built once.

The MCP server process owns retrieval, patching and execution. `services/api` holds a client
session against it and imports none of this — the boundary is a process boundary, not a
naming convention, and a test walks the AST to keep it that way.

Built lazily so importing the module (to read the registry, generate schemas, or run a unit
test) does not load an embedding model.
"""

from functools import lru_cache
from pathlib import Path

from packages.core.config import Settings, get_settings
from packages.rag.embeddings import EmbeddingBackend, build_backend
from packages.rag.retrieval import Retriever
from packages.rag.service import RagService
from packages.rag.store import Store


class ServerContext:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.embedder: EmbeddingBackend = build_backend(settings)
        self.store = Store(settings.db_path, dim=self.embedder.dim)
        self.rag = RagService(self.store, self.embedder)
        self.retriever = Retriever(self.store, self.embedder, rrf_k=settings.rrf_k)

    @property
    def repo_root(self) -> Path:
        """The repository the agent may inspect and patch.

        Resolved once here so every consumer shares one notion of the boundary; containment
        checks in #14 are meaningless if two modules disagree about where the root is.
        """
        return Path(self.settings.repo_path).resolve()


@lru_cache(maxsize=1)
def get_context() -> ServerContext:
    return ServerContext(get_settings())
