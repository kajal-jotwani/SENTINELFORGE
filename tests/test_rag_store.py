"""Store tests: the matrix is a cache, SQLite is the truth, and the two must not drift."""

from pathlib import Path

import numpy as np
import pytest

from packages.core.types import Locator, SourceSpan
from packages.rag.store import Store, VectorDimensionError, pack, unpack

DIM = 4
_LINES = SourceSpan(filename="a.py", locator=Locator(kind="lines", line_start=1, line_end=2))


def _unit(index: int) -> np.ndarray:
    vector = np.zeros(DIM, dtype=np.float32)
    vector[index % DIM] = 1.0
    return vector


DOC = "d0"


def _insert_chunk(store: Store, chunk_id: str, span: SourceSpan, doc_id: str = DOC) -> None:
    """Content on `chunks`, citation on `doc_chunks` — the schema's split."""
    with store.transaction() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO documents (doc_id, collection, filename, media_type, "
            "content_sha256, byte_size, ingested_at, injection_severity) "
            "VALUES (?, 'docs', ?, 'text', 'x', 1, '2026-01-01T00:00:00+00:00', 'low')",
            (doc_id, f"{doc_id}.txt"),
        )
        conn.execute(
            "INSERT OR IGNORE INTO chunks (chunk_id, text, token_count) VALUES (?, 'text', 1)",
            (chunk_id,),
        )
        conn.execute(
            "INSERT OR REPLACE INTO doc_chunks (doc_id, chunk_id, ordinal, filename, "
            "locator_kind, page, section, line_start, line_end) VALUES (?, ?, 0, ?, ?, ?, ?, ?, ?)",
            (
                doc_id,
                chunk_id,
                span.filename,
                span.locator.kind,
                span.locator.page,
                span.locator.section,
                span.locator.line_start,
                span.locator.line_end,
            ),
        )


def test_schema_is_created_on_first_open(store_db: str) -> None:
    store = Store(store_db, dim=DIM)
    names = {
        row["name"]
        for row in store.connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    assert {"documents", "chunks", "doc_chunks", "vectors"} <= names
    store.close()


def test_opening_an_existing_database_is_idempotent(store_db: str) -> None:
    Store(store_db, dim=DIM).close()
    store = Store(store_db, dim=DIM)
    assert store.chunk_count() == 0
    store.close()


def test_foreign_keys_are_on(store_db: str) -> None:
    """Reference-counted deletion is built on cascade; SQLite has it off by default."""
    store = Store(store_db, dim=DIM)
    assert store.connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    store.close()


def test_vector_roundtrip_preserves_values(store_db: str) -> None:
    store = Store(store_db, dim=DIM)
    _insert_chunk(store, "c1", _LINES)
    store.put_vectors([("c1", _unit(0))])

    assert store.snapshot()[1] == ["c1"]
    assert np.array_equal(store.snapshot()[0][0], _unit(0))
    store.close()


def test_matrix_survives_a_reopen(store_db: str) -> None:
    """The matrix is derived state; a restart must rebuild it from the table."""
    store = Store(store_db, dim=DIM)
    for i in range(3):
        _insert_chunk(store, f"c{i}", _LINES)
    store.put_vectors([(f"c{i}", _unit(i)) for i in range(3)])
    store.close()

    reopened = Store(store_db, dim=DIM)
    assert reopened.snapshot()[0].shape == (3, DIM)
    assert reopened.snapshot()[1] == ["c0", "c1", "c2"]
    reopened.close()


def test_matrix_row_order_matches_chunk_id_order(store_db: str) -> None:
    """Retrieval maps a row index back to a chunk id; a mismatch cites the wrong source."""
    store = Store(store_db, dim=DIM)
    for i in range(4):
        _insert_chunk(store, f"c{i}", _LINES)
    store.put_vectors([(f"c{i}", _unit(i)) for i in range(4)])

    matrix, ids = store.snapshot()
    for row, chunk_id in enumerate(ids):
        assert np.array_equal(matrix[row], _unit(int(chunk_id[1:])))
    store.close()


def test_wrong_width_vector_is_rejected_on_write(store_db: str) -> None:
    store = Store(store_db, dim=DIM)
    _insert_chunk(store, "c1", _LINES)
    with pytest.raises(VectorDimensionError):
        store.put_vectors([("c1", np.ones(DIM + 1, dtype=np.float32))])
    store.close()


def test_index_written_by_a_different_model_is_refused_loudly(store_db: str) -> None:
    """Silently mixing widths would produce a matrix that cannot be multiplied."""
    store = Store(store_db, dim=DIM)
    _insert_chunk(store, "c1", _LINES)
    store.put_vectors([("c1", _unit(0))])
    store.close()

    with pytest.raises(VectorDimensionError) as excinfo:
        Store(store_db, dim=DIM + 1)
    assert "rebuilt" in str(excinfo.value)


def test_deleting_a_chunk_cascades_to_its_vector(store_db: str) -> None:
    store = Store(store_db, dim=DIM)
    _insert_chunk(store, "c1", _LINES)
    store.put_vectors([("c1", _unit(0))])

    with store.transaction() as conn:
        conn.execute("DELETE FROM chunks WHERE chunk_id = 'c1'")
    store.reload()

    matrix, ids = store.snapshot()
    assert matrix.shape == (0, DIM)
    assert ids == []
    store.close()


def test_failed_transaction_leaves_no_partial_write(store_db: str) -> None:
    store = Store(store_db, dim=DIM)
    with pytest.raises(RuntimeError), store.transaction() as conn:
        conn.execute("INSERT INTO chunks (chunk_id, text, token_count) VALUES ('c9', 't', 1)")
        raise RuntimeError("boom")

    assert store.chunk_count() == 0
    store.close()


def test_span_survives_the_roundtrip_through_columns(store_db: str) -> None:
    """The citation contract has to hold across storage, not just in memory."""
    store = Store(store_db, dim=DIM)
    spans = [
        SourceSpan(filename="guide.pdf", locator=Locator(kind="page", page=7)),
        SourceSpan(filename="h.md", locator=Locator(kind="section", section="Security > Sandbox")),
        SourceSpan(filename="api.py", locator=Locator(kind="lines", line_start=120, line_end=148)),
    ]
    for index, span in enumerate(spans):
        _insert_chunk(store, f"c{index}", span)

    assert [store.span_for(f"c{i}") for i in range(3)] == spans

    code_span = store.span_for("c2")
    assert code_span is not None
    assert code_span.render() == "api.py:120-148"
    store.close()


def test_span_for_unknown_chunk_is_none(store_db: str) -> None:
    store = Store(store_db, dim=DIM)
    assert store.span_for("nope") is None
    store.close()


def test_pack_is_little_endian_float32() -> None:
    """A database written on one machine has to read on another."""
    blob = pack(np.array([1.0, 2.0], dtype=np.float32))
    assert blob == b"\x00\x00\x80?\x00\x00\x00@"
    assert np.array_equal(unpack(blob), np.array([1.0, 2.0], dtype=np.float32))


def test_parent_directory_is_created(tmp_path: Path) -> None:
    """Render's /tmp is empty on cold start; the store must not require a pre-made directory."""
    store = Store(str(tmp_path / "nested" / "deep" / "index.db"), dim=DIM)
    assert store.document_count() == 0
    store.close()


# --- regression: the matrix and its labels must not drift apart -------------------------


def test_rewriting_a_vector_does_not_reorder_the_matrix(store_db: str) -> None:
    """INSERT OR REPLACE moves a row's rowid to the end; ordering by it permutes the matrix.

    Retrieval maps a row index back to a chunk id, so a permutation cites the wrong source.
    """
    store = Store(store_db, dim=DIM)
    for i in range(3):
        _insert_chunk(store, f"c{i}", _LINES)
    store.put_vectors([(f"c{i}", _unit(i)) for i in range(3)])

    before = store.snapshot()[1]
    store.put_vectors([("c0", _unit(0))])
    matrix, after = store.snapshot()

    assert after == before
    for row, chunk_id in enumerate(after):
        assert np.array_equal(matrix[row], _unit(int(chunk_id[1:])))
    store.close()


def test_reload_failure_does_not_leave_ids_ahead_of_the_matrix(store_db: str) -> None:
    """A half-applied reload cites wrongly rather than failing, which is worse than failing."""
    store = Store(store_db, dim=DIM)
    _insert_chunk(store, "a", _LINES)
    store.put_vectors([("a", _unit(0))])

    _insert_chunk(store, "b", _LINES)
    with store.transaction() as conn:
        conn.execute(
            "INSERT INTO vectors (chunk_id, dim, vec) VALUES ('b', ?, ?)",
            (DIM + 1, pack(np.ones(DIM + 1, dtype=np.float32))),
        )

    with pytest.raises(VectorDimensionError):
        store.reload()

    matrix, ids = store.snapshot()
    assert len(ids) == matrix.shape[0], "ids and rows disagree after a failed reload"
    store.close()


def test_blob_of_the_wrong_width_is_caught_by_the_guard(store_db: str) -> None:
    """The dim column is a label; trusting it lets a short blob reach numpy instead."""
    store = Store(store_db, dim=DIM)
    _insert_chunk(store, "a", _LINES)
    with store.transaction() as conn:
        conn.execute(
            "INSERT INTO vectors (chunk_id, dim, vec) VALUES ('a', ?, ?)",
            (DIM, pack(np.ones(DIM + 4, dtype=np.float32))),
        )

    with pytest.raises(VectorDimensionError):
        store.reload()
    store.close()


def test_nested_transaction_rolls_back_as_one_unit(store_db: str) -> None:
    """Ingest is document + chunks + vectors; an inner commit would leave half of it."""
    store = Store(store_db, dim=DIM)
    with pytest.raises(RuntimeError), store.transaction() as conn:
        conn.execute("INSERT INTO chunks (chunk_id, text, token_count) VALUES ('n1', 't', 1)")
        store.put_vectors([("n1", _unit(0))])
        raise RuntimeError("ingest failed halfway")

    assert store.chunk_count() == 0
    assert store.snapshot()[1] == []
    store.close()


def test_matrix_is_not_writable_through_the_snapshot(store_db: str) -> None:
    store = Store(store_db, dim=DIM)
    _insert_chunk(store, "c1", _LINES)
    store.put_vectors([("c1", _unit(0))])

    matrix, _ = store.snapshot()
    with pytest.raises(ValueError):
        matrix[0, 0] = 99.0
    store.close()


def test_concurrent_writes_and_reads_do_not_corrupt_the_store(store_db: str) -> None:
    """check_same_thread=False removes CPython's guard; the lock is what replaces it.

    FastAPI runs sync endpoints in a threadpool, so this is the deployed shape.
    """
    import threading

    store = Store(store_db, dim=DIM)
    for i in range(8):
        _insert_chunk(store, f"c{i}", _LINES)

    failures: list[BaseException] = []

    def writer(seed: int) -> None:
        try:
            for _ in range(60):
                store.put_vectors([(f"c{seed}", _unit(seed))])
        except BaseException as exc:
            failures.append(exc)

    def reader() -> None:
        try:
            for _ in range(60):
                matrix, ids = store.snapshot()
                assert matrix.shape[0] == len(ids)
        except BaseException as exc:
            failures.append(exc)

    threads = [threading.Thread(target=writer, args=(i,)) for i in range(4)]
    threads += [threading.Thread(target=reader) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert not failures, f"{len(failures)} threads failed, first: {failures[0]!r}"
    store.close()


def test_insert_or_replace_on_chunks_would_discard_the_vector(store_db: str) -> None:
    """Pins why the schema comment forbids REPLACE: with FKs on, it cascades to children."""
    store = Store(store_db, dim=DIM)
    _insert_chunk(store, "c1", _LINES)
    store.put_vectors([("c1", _unit(0))])

    with store.transaction() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO chunks (chunk_id, text, token_count) VALUES ('c1', 't', 1)"
        )
    store.reload()
    assert store.snapshot()[1] == [], "REPLACE no longer cascades; update the schema comment"

    store.put_vectors([("c1", _unit(0))])
    with store.transaction() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO chunks (chunk_id, text, token_count) VALUES ('c1', 't', 1)"
        )
    store.reload()
    assert store.snapshot()[1] == ["c1"]
    store.close()
