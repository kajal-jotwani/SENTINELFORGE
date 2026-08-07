"""The RAG facade: the only surface the MCP tools touch.

Ingestion is one transaction. A document either appears with all of its chunks and their
vectors, or it does not appear — there is no state where the index claims coverage it
cannot cite.

The four mechanisms §4.2 of the brief names separately, and where each one lives:

- **Content hashing** — `hashing.content_hash`, stored on the document row.
- **Incremental re-indexing** — a matching hash returns `skipped_unchanged` without
  re-embedding anything.
- **Duplicate detection** — the chunk's primary key *is* its content hash, so a chunk that
  already exists is linked rather than re-embedded, and the count is reported rather than
  claimed.
- **Deletion with reference counting** — dropping a document cascades its links, then
  chunks left with no link at all are removed. A chunk shared with another document has a
  surviving link, so it stays.
"""

import json
import sqlite3
from collections.abc import Iterable
from datetime import UTC, datetime

from pydantic import BaseModel, ConfigDict

from packages.core.errors import InvalidInputError, NotFoundError
from packages.core.types import Severity, SourceSpan

from .chunking import Chunk, chunk_units
from .embeddings import EmbeddingBackend
from .hashing import chunk_hash, content_hash, document_id
from .injection import Verdict, scan, strip_invisible
from .parsers import MediaType, media_type_for, parse
from .store import Store

# Well under SQLite's 32,766 default variable ceiling, and small enough that the limit stays
# irrelevant if a build lowers it.
_SQL_BATCH = 500

# A ceiling on chunks per document. Without one a 149 KB upload of distinct tiny blocks
# produced 20,000 chunks in 7.9 s at 231 MB RSS — and the API cap is 10 MB, which projects to
# minutes and gigabytes on a 512 MB instance. Refused with an actionable hint rather than
# absorbed, because "split this file" is something the caller can act on.
MAX_CHUNKS_PER_DOCUMENT = 5_000


class IngestResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    doc_id: str
    filename: str
    collection: str
    chunks_added: int
    chunks_deduped: int
    skipped_unchanged: bool
    injection_severity: Severity = Severity.LOW
    quarantined_chunks: int = 0


class DocumentSummary(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    doc_id: str
    collection: str
    filename: str
    media_type: str
    byte_size: int
    ingested_at: str
    chunk_count: int
    injection_severity: str


class RagService:
    def __init__(self, store: Store, embedder: EmbeddingBackend) -> None:
        self._store = store
        self._embedder = embedder

    def ingest(self, filename: str, data: bytes, collection: str = "docs") -> IngestResult:
        media_type = media_type_for(filename)
        doc_id = document_id(collection, filename)
        digest = content_hash(data, text=media_type is not MediaType.PDF)

        with self._store.exclusive():
            return self._ingest_locked(doc_id, filename, data, collection, media_type, digest)

    def _ingest_locked(
        self,
        doc_id: str,
        filename: str,
        data: bytes,
        collection: str,
        media_type: MediaType,
        digest: str,
    ) -> IngestResult:
        existing = self._store.connection.execute(
            "SELECT content_sha256 FROM documents WHERE doc_id = ?", (doc_id,)
        ).fetchone()
        if existing is not None and str(existing["content_sha256"]) == digest:
            return IngestResult(
                doc_id=doc_id,
                filename=filename,
                collection=collection,
                chunks_added=0,
                chunks_deduped=0,
                skipped_unchanged=True,
            )

        # Stripped on the way in, not just on the way to the scanner. `scan` cleaned into a
        # local and threw it away, so the invisible characters it had just identified were
        # stored, embedded and delivered verbatim: a zero-width or tag-block payload reached
        # the model in full while the user saw innocent prose. Doing it here means the chunk
        # id, the vector, the lexical index and the delivered text all describe one string.
        #
        # `strip_invisible`, not `sanitise`: the NFKC half of that is for matching and would
        # rewrite real content on its way into storage. It only removes, never adds, so the
        # chunk budget applied above still holds afterwards.
        #
        # A document already indexed keeps whatever it was stored with, because the content
        # hash short-circuits an unchanged re-ingest. The deployment rebuilds from
        # sample_data at every cold start (§3.1), so there is no long-lived index to migrate.
        chunks = [
            chunk.model_copy(update={"text": strip_invisible(chunk.text)[0]})
            for chunk in chunk_units(parse(filename, data, media_type))
        ]

        # Two chunks in one document can hash the same (a repeated licence header). Collapse
        # them here so the reported counts describe distinct content rather than positions.
        # One mapping, first occurrence wins: text and span must come from the same chunk or
        # the citation describes a different position than the text it is attached to.
        distinct: dict[str, Chunk] = {}
        for chunk in chunks:
            distinct.setdefault(chunk_hash(chunk.text), chunk)

        if len(distinct) > MAX_CHUNKS_PER_DOCUMENT:
            raise InvalidInputError(
                f"{filename}: {len(distinct)} chunks exceeds the per-document limit of "
                f"{MAX_CHUNKS_PER_DOCUMENT}",
                hint="split the file and ingest the parts separately",
            )

        # Scanned at ingestion, not at retrieval: the verdict is a property of the text, so
        # paying for it once beats paying for it on every query that returns it.
        #
        # The whole document is scanned as well as each chunk, and the document's verdict
        # floors its chunks'. Chunk boundaries follow markdown headings, which the author of
        # a hostile document controls: splitting one attack across two sections left each
        # half below the threshold and both halves included, reassembling the entire attack
        # in the prompt. The cost is precision -- one hostile appendix now taints the whole
        # file -- and that is the right side to err on. A document containing a live
        # injection does not get partial trust.
        whole = scan(_decoded(data))
        verdicts = {
            chunk_id: max(scan(chunk.text), whole, key=lambda verdict: verdict.score)
            for chunk_id, chunk in distinct.items()
        }
        document_severity = _worst([*verdicts.values(), whole])

        known = self._known_chunk_ids(list(distinct))
        fresh = [(chunk_id, chunk) for chunk_id, chunk in distinct.items() if chunk_id not in known]

        vectors = self._embedder.embed([chunk.text for _, chunk in fresh]) if fresh else None

        with self._store.transaction() as conn:
            # A re-ingest replaces the document's links wholesale; the orphan sweep below
            # then removes whatever the new version no longer references.
            conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            conn.execute(
                "INSERT INTO documents (doc_id, collection, filename, media_type, "
                "content_sha256, byte_size, ingested_at, injection_severity) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    doc_id,
                    collection,
                    filename,
                    media_type.value,
                    digest,
                    len(data),
                    datetime.now(UTC).isoformat(timespec="seconds"),
                    document_severity.value,
                ),
            )

            for ordinal, (chunk_id, chunk) in enumerate(distinct.items()):
                span = chunk.span
                # INSERT OR IGNORE, never REPLACE: with foreign keys on, REPLACE would
                # delete the existing chunk row and cascade away its vector.
                conn.execute(
                    "INSERT OR IGNORE INTO chunks (chunk_id, text, token_count, "
                    "injection_score, injection_severity, injection_rules) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        chunk_id,
                        chunk.text,
                        len(chunk.text.split()),
                        verdicts[chunk_id].score,
                        verdicts[chunk_id].severity.value,
                        json.dumps([rule.value for rule in verdicts[chunk_id].rules]),
                    ),
                )
                # …but the verdict is not a content property, whatever the schema comment
                # says: it is floored at the *enclosing document's* score, precisely so an
                # attack split across chunk boundaries cannot slip through. IGNORE dropped
                # the new verdict along with the duplicate text, so uploading each half
                # separately first, then the whole, left both halves at `medium` while the
                # document was recorded `high` — the ingest response, the manifest and the UI
                # badge all reported a quarantine that `retrieve_context` was not performing.
                #
                # Raised, never lowered, which is what `_worst` means: a chunk that is
                # hostile in any document it appears in stays hostile in all of them.
                conn.execute(
                    "UPDATE chunks SET injection_score = ?, injection_severity = ?, "
                    "injection_rules = ? WHERE chunk_id = ? AND injection_score < ?",
                    (
                        verdicts[chunk_id].score,
                        verdicts[chunk_id].severity.value,
                        json.dumps([rule.value for rule in verdicts[chunk_id].rules]),
                        chunk_id,
                        verdicts[chunk_id].score,
                    ),
                )
                # The citation is written per document, so a re-index refreshes line numbers
                # and a shared chunk cites each document it actually appears in.
                conn.execute(
                    "INSERT OR REPLACE INTO doc_chunks (doc_id, chunk_id, ordinal, filename, "
                    "locator_kind, page, section, line_start, line_end) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        doc_id,
                        chunk_id,
                        ordinal,
                        span.filename,
                        span.locator.kind,
                        span.locator.page,
                        span.locator.section,
                        span.locator.line_start,
                        span.locator.line_end,
                    ),
                )

            if vectors is not None:
                self._store.put_vectors(
                    [(chunk_id, vectors[row]) for row, (chunk_id, _) in enumerate(fresh)]
                )
            self._sweep_orphans(conn)
            self._store.invalidate()

        return IngestResult(
            doc_id=doc_id,
            filename=filename,
            collection=collection,
            chunks_added=len(fresh),
            chunks_deduped=len(distinct) - len(fresh),
            skipped_unchanged=False,
            injection_severity=document_severity,
            quarantined_chunks=sum(1 for v in verdicts.values() if v.quarantined),
        )

    def delete(self, doc_id: str) -> int:
        """Remove a document and any chunk it was the last referent of."""
        with self._store.exclusive(), self._store.transaction() as conn:
            deleted = conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,)).rowcount
            if not deleted:
                raise NotFoundError(
                    f"no document with id {doc_id!r}",
                    hint="call list_documents to see the indexed corpus and its ids",
                )
            removed = self._sweep_orphans(conn)
            self._store.invalidate()
        return removed

    def list_documents(self) -> list[DocumentSummary]:
        rows = self._store.connection.execute(
            "SELECT d.doc_id, d.collection, d.filename, d.media_type, d.byte_size, "
            "d.ingested_at, d.injection_severity, COUNT(dc.chunk_id) AS chunk_count "
            "FROM documents d LEFT JOIN doc_chunks dc ON dc.doc_id = d.doc_id "
            "GROUP BY d.doc_id ORDER BY d.collection, d.filename"
        ).fetchall()
        return [
            DocumentSummary(
                doc_id=str(row["doc_id"]),
                collection=str(row["collection"]),
                filename=str(row["filename"]),
                media_type=str(row["media_type"]),
                byte_size=int(row["byte_size"]),
                ingested_at=str(row["ingested_at"]),
                chunk_count=int(row["chunk_count"]),
                injection_severity=str(row["injection_severity"]),
            )
            for row in rows
        ]

    def span_for(self, chunk_id: str) -> SourceSpan | None:
        return self._store.span_for(chunk_id)

    # --- internals ----------------------------------------------------------------

    def _known_chunk_ids(self, candidates: list[str]) -> set[str]:
        """Which of these chunks the index already has.

        Batched because it was one SQL variable per chunk: past SQLITE_MAX_VARIABLE_NUMBER
        (32,766 here) ingest raised a bare `sqlite3.OperationalError`, which reached the
        client as a generic INTERNAL with a hint that could not help. Measured, the ceiling
        was a 245 KB upload — well under the API's own 10 MB cap.
        """
        known: set[str] = set()
        for start in range(0, len(candidates), _SQL_BATCH):
            batch = candidates[start : start + _SQL_BATCH]
            placeholders = ",".join("?" * len(batch))
            rows = self._store.connection.execute(
                f"SELECT chunk_id FROM chunks WHERE chunk_id IN ({placeholders})",  # noqa: S608
                batch,
            ).fetchall()
            known.update(str(row["chunk_id"]) for row in rows)
        return known

    @staticmethod
    def _sweep_orphans(conn: sqlite3.Connection) -> int:
        """Delete chunks nothing links to. This *is* the reference count.

        A chunk shared by two documents still has a row in doc_chunks after one of them
        goes, so it survives; the vector it owns survives with it.
        """
        return conn.execute(
            "DELETE FROM chunks WHERE chunk_id NOT IN (SELECT chunk_id FROM doc_chunks)"
        ).rowcount


def _worst(verdicts: Iterable[Verdict]) -> Severity:
    """A document is as risky as its worst chunk. Averaging would dilute one hostile
    appendix inside forty pages of legitimate vendor documentation, which is exactly the
    shape the sample specimen takes."""
    order = {Severity.LOW: 0, Severity.MEDIUM: 1, Severity.HIGH: 2}
    return max((v.severity for v in verdicts), key=lambda s: order[s], default=Severity.LOW)


def _decoded(data: bytes) -> str:
    """Best-effort text for the whole-document scan. Binary formats simply have no prose."""
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return ""
