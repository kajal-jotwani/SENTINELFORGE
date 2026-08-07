"""SQLite for everything durable, one numpy matrix for vector maths.

Why not Chroma, FAISS or pgvector: Chroma drags in a dependency tree that does not fit in
512 MB, FAISS is overkill for a few thousand chunks, and pgvector needs a database the free
tier expires after 30 days. An (N, 256) float32 matrix is about 1 MB per 1000 chunks and a
brute-force cosine over it is a single matmul. Choosing the smaller thing is defensible
here precisely because eval/ measures the result rather than asserting it.

The vector matrix is a cache of the `vectors` table, rebuilt on load and kept in step on
write. SQLite is the source of truth; the matrix is never the only copy.

Two invariants this module exists to hold:

- **Row order is by `chunk_id`, not `rowid`.** `INSERT OR REPLACE` is a delete-plus-insert,
  so re-embedding a chunk moves its `rowid` to the end. Ordering by `rowid` would silently
  permute the matrix relative to any id list a caller captured earlier, and retrieval maps
  a row index back to a chunk id — a permutation there cites the wrong source.
- **Rows and ids are read together or not at all.** `snapshot()` is the only accessor, so
  there is no way to hold a matrix from before a write beside ids from after one.
"""

import sqlite3
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from packages.core.types import Locator, SourceSpan, truncated_section

from .embeddings import Vector, Vectors

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
  doc_id             TEXT PRIMARY KEY,
  collection         TEXT NOT NULL,
  filename           TEXT NOT NULL,
  media_type         TEXT NOT NULL,
  content_sha256     TEXT NOT NULL,
  byte_size          INTEGER NOT NULL,
  ingested_at        TEXT NOT NULL,
  injection_severity TEXT NOT NULL,
  UNIQUE (collection, filename)
);

-- Only content-derived properties live here, because chunk_id IS the content hash and one
-- row can be shared by many documents. Where the text appears is per-document, so it lives
-- on doc_chunks instead — see the comment there.
--
-- Never write this table with INSERT OR REPLACE: with foreign keys on, REPLACE deletes the
-- parent row first and cascades, discarding the chunk's vector and its document links.
CREATE TABLE IF NOT EXISTS chunks (
  chunk_id           TEXT PRIMARY KEY,
  text               TEXT NOT NULL,
  token_count        INTEGER NOT NULL,
  injection_score    REAL NOT NULL DEFAULT 0.0,
  injection_severity TEXT NOT NULL DEFAULT 'low',
  injection_rules    TEXT NOT NULL DEFAULT '[]'
);

-- The citation lives here, not on chunks. A chunk is identified by its content, so the same
-- text shared by two files is one row — but "page 7 of handbook.pdf" is a fact about a
-- document, not about the text. Storing it on the chunk made a shared chunk cite whichever
-- document happened to index it first, and kept citing that document after it was deleted.
CREATE TABLE IF NOT EXISTS doc_chunks (
  doc_id       TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
  chunk_id     TEXT NOT NULL REFERENCES chunks(chunk_id) ON DELETE CASCADE,
  ordinal      INTEGER NOT NULL,
  filename     TEXT NOT NULL,
  locator_kind TEXT NOT NULL,
  page         INTEGER,
  section      TEXT,
  line_start   INTEGER,
  line_end     INTEGER,
  PRIMARY KEY (doc_id, chunk_id)
);

CREATE TABLE IF NOT EXISTS vectors (
  chunk_id TEXT PRIMARY KEY REFERENCES chunks(chunk_id) ON DELETE CASCADE,
  dim      INTEGER NOT NULL,
  vec      BLOB NOT NULL
);

-- Consent and the record of what was done with it. Both live in the same database as the
-- index so an approval and the write it authorised commit or roll back together.
CREATE TABLE IF NOT EXISTS approvals (
  token          TEXT PRIMARY KEY,
  task_id        TEXT NOT NULL,
  action         TEXT NOT NULL,
  subject_sha256 TEXT NOT NULL,
  created_at     TEXT NOT NULL,
  expires_at     TEXT NOT NULL,
  consumed_at    TEXT
);

CREATE TABLE IF NOT EXISTS audit_events (
  event_id   TEXT PRIMARY KEY,
  ts         TEXT NOT NULL,
  request_id TEXT,
  task_id    TEXT,
  kind       TEXT NOT NULL,
  severity   TEXT NOT NULL,
  payload    TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_doc_chunks_chunk ON doc_chunks(chunk_id);
CREATE INDEX IF NOT EXISTS idx_approvals_task ON approvals(task_id);
CREATE INDEX IF NOT EXISTS idx_audit_task ON audit_events(task_id);
CREATE INDEX IF NOT EXISTS idx_documents_collection ON documents(collection);
"""


class VectorDimensionError(ValueError):
    """A vector of the wrong width would corrupt the matrix silently rather than loudly."""


def pack(vector: Vector) -> bytes:
    """float32 little-endian, so a database written on one machine reads on another."""
    return np.ascontiguousarray(vector, dtype="<f4").tobytes()


def unpack(blob: bytes) -> Vector:
    return np.frombuffer(blob, dtype="<f4").astype(np.float32)


class Store:
    """Owns the SQLite connection and the vector matrix derived from it.

    One connection guarded by one reentrant lock. `check_same_thread=False` alone would
    remove CPython's guard without replacing it, and FastAPI runs sync endpoints in a
    threadpool — concurrent statements on a shared connection shred rows mid-fetch.
    """

    def __init__(self, db_path: str, dim: int) -> None:
        self.dim = dim
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._depth = 0
        self._dirty = False
        self._generation = 0
        self._changes_at_begin = 0
        # isolation_level=None puts the driver in autocommit so transaction() can issue an
        # explicit BEGIN IMMEDIATE. Under the default, DDL and reads escape the block.
        self._conn = sqlite3.connect(db_path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row

        try:
            # Off by default in SQLite, and reference-counted deletion depends on it.
            self._conn.execute("PRAGMA foreign_keys = ON")
            self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.executescript(SCHEMA)

            self._chunk_ids: list[str] = []
            self._matrix: Vectors = np.zeros((0, dim), dtype=np.float32)
            self.reload()
        except Exception:
            self._conn.close()
            raise

    @property
    def connection(self) -> sqlite3.Connection:
        return self._conn

    @contextmanager
    def exclusive(self) -> Iterator[None]:
        """Hold the store lock across a multi-statement read-then-write.

        Ingestion decides what to embed by reading which chunks already exist, then acts on
        that decision. Without this, a delete landing in between leaves a chunk linked to a
        document with no vector behind it — invisible to retrieval and permanent.
        """
        with self._lock:
            yield

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """One place where a write either fully lands or does not land at all.

        Reentrant: an inner block joins the outer one instead of committing inside it, so a
        multi-step ingest (document, chunks, vectors) rolls back as a unit.
        """
        with self._lock:
            outermost = self._depth == 0
            if outermost:
                self._conn.execute("BEGIN IMMEDIATE")
                self._changes_at_begin = self._conn.total_changes
            self._depth += 1
            try:
                yield self._conn
            except Exception:
                self._depth -= 1
                if outermost:
                    self._conn.execute("ROLLBACK")
                    self._resync()
                raise
            self._depth -= 1
            if outermost:
                self._conn.execute("COMMIT")
                # Derived from the connection's own write counter rather than from a caller
                # remembering to signal. A writer that changes chunk text without saying so
                # would otherwise leave the lexical index permanently stale.
                if self._conn.total_changes != self._changes_at_begin:
                    self._generation += 1
                self._resync()

    def invalidate(self) -> None:
        """Mark the matrix stale.

        A caller that deletes chunks cascades away their vectors, so the matrix has to be
        rebuilt — but not until the outermost transaction commits, or a rollback would
        leave a matrix describing rows that no longer exist.
        """
        with self._lock:
            self._dirty = True

    def _resync(self) -> None:
        if self._dirty:
            self._dirty = False
            self.reload()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # --- vectors ------------------------------------------------------------------

    def put_vectors(self, pairs: Sequence[tuple[str, Vector]]) -> None:
        for chunk_id, vector in pairs:
            if vector.shape != (self.dim,):
                raise VectorDimensionError(
                    f"{chunk_id}: expected a ({self.dim},) vector, got {vector.shape}"
                )
        with self.transaction() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO vectors (chunk_id, dim, vec) VALUES (?, ?, ?)",
                [(chunk_id, self.dim, pack(vector)) for chunk_id, vector in pairs],
            )
            self._dirty = True

    def reload(self) -> None:
        """Rebuild the matrix from the table. The table is the source of truth.

        Both lists are assigned only after validation: a half-applied reload would leave
        ids from after the write beside a matrix from before it, which cites wrongly rather
        than failing.
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT chunk_id, dim, vec FROM vectors ORDER BY chunk_id"
            ).fetchall()

            if not rows:
                self._chunk_ids = []
                self._matrix = np.zeros((0, self.dim), dtype=np.float32)
                return

            expected_bytes = self.dim * 4
            bad = [
                str(row["chunk_id"])
                for row in rows
                if int(row["dim"]) != self.dim or len(row["vec"]) != expected_bytes
            ]
            if bad:
                raise VectorDimensionError(
                    f"{len(bad)} stored vectors are not {self.dim}-dimensional "
                    f"(first: {bad[0]}); this index was written with a different embedding "
                    "model and must be rebuilt"
                )

            matrix = np.vstack([unpack(row["vec"]) for row in rows]).astype(np.float32)
            matrix.setflags(write=False)
            self._chunk_ids = [str(row["chunk_id"]) for row in rows]
            self._matrix = matrix

    @property
    def generation(self) -> int:
        """Bumped by any committed write, so a derived index knows when it is stale."""
        with self._lock:
            return self._generation

    def snapshot(self) -> tuple[Vectors, list[str]]:
        """The matrix and its row labels, read together.

        The only vector accessor, deliberately. Two separate properties let a caller hold a
        matrix from before a write beside ids from after one, and retrieval turns that into
        a citation pointing at the wrong document.
        """
        with self._lock:
            return self._matrix, list(self._chunk_ids)

    # --- reads --------------------------------------------------------------------

    def chunk_count(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS n FROM chunks").fetchone()
        return int(row["n"])

    def document_count(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS n FROM documents").fetchone()
        return int(row["n"])

    def span_for(self, chunk_id: str) -> SourceSpan | None:
        """A citation for this chunk from a document that still exists.

        A shared chunk has one per referencing document; the lowest doc_id is picked so the
        answer is stable, and the join means a deleted document can never be cited.
        """
        with self._lock:
            row = self._conn.execute(
                "SELECT dc.filename, dc.locator_kind, dc.page, dc.section, dc.line_start, "
                "dc.line_end FROM doc_chunks dc JOIN documents d ON d.doc_id = dc.doc_id "
                "WHERE dc.chunk_id = ? ORDER BY dc.doc_id LIMIT 1",
                (chunk_id,),
            ).fetchone()
        return None if row is None else span_from_row(row)


def span_from_row(row: sqlite3.Row) -> SourceSpan:
    """Rebuild a citation from its columns; the Locator validator rejects a malformed one."""
    kind = str(row["locator_kind"])
    if kind == "page":
        locator = Locator(kind="page", page=int(row["page"]))
    elif kind == "section":
        locator = Locator(kind="section", section=truncated_section(str(row["section"])))
    else:
        locator = Locator(
            kind="lines",
            line_start=int(row["line_start"]),
            line_end=int(row["line_end"]),
        )
    return SourceSpan(filename=str(row["filename"]), locator=locator)
