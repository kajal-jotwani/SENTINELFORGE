"""Dense and lexical retrieval, fused.

Neither retriever is sufficient alone, and the failure modes are opposite. Dense embeddings
miss exact identifiers — `RLIMIT_NPROC` is one out-of-vocabulary token to a static model, so
the vector says almost nothing. BM25 misses paraphrase — "how much memory can it use"
shares no term with a passage that says "address space is capped". Fusing them covers both.

BM25 is hand-rolled at about forty lines rather than imported. At this corpus size the
performance is identical, and being able to explain every term of the scoring function in a
live discussion is worth more than a dependency.

Fusion is Reciprocal Rank Fusion: `score(d) = sum over retrievers of 1/(k + rank(d))`.
It consumes *ranks*, not scores, which is the point — a cosine in [-1, 1] and a BM25 score
in [0, inf) have no common scale, and any attempt to normalise them invents one.
"""

import math
import re
from collections import Counter, defaultdict
from collections.abc import Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict

from packages.core.types import Severity, SourceSpan

from .embeddings import EmbeddingBackend
from .store import Store, span_from_row

K1 = 1.2
B = 0.75

# Underscores are word characters here so RLIMIT_NPROC stays one token. Splitting it into
# "rlimit" and "nproc" is exactly the failure the lexical retriever exists to prevent.
_TOKEN = re.compile(r"[a-z0-9_]+")


def tokenise(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class RetrievalResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk_id: str
    text: str
    span: SourceSpan
    citation: str
    score: float
    injection_severity: Severity = Severity.LOW
    quarantined: bool = False


class Bm25Index:
    """Okapi BM25 over an in-memory inverted index."""

    def __init__(self, documents: Sequence[tuple[str, str]]) -> None:
        self.chunk_ids = [chunk_id for chunk_id, _ in documents]
        self._postings: dict[str, dict[int, int]] = defaultdict(dict)
        self._lengths: list[int] = []

        for position, (_, text) in enumerate(documents):
            terms = tokenise(text)
            self._lengths.append(len(terms))
            for term, count in Counter(terms).items():
                self._postings[term][position] = count

        self._average_length = (sum(self._lengths) / len(self._lengths)) if self._lengths else 0.0

    def search(
        self, query: str, limit: int, allowed: set[str] | None = None
    ) -> list[tuple[str, float]]:
        if not self.chunk_ids or self._average_length == 0:
            return []

        total = len(self.chunk_ids)
        scores: dict[int, float] = defaultdict(float)

        # Query terms are de-duplicated. Repeating a term in a query says nothing extra
        # about which document answers it, and summing it twice would let a query stutter
        # its way past the k1 saturation the corpus side deliberately applies.
        for term in set(tokenise(query)):
            postings = self._postings.get(term)
            if not postings:
                continue
            # Robertson-Sparck-Jones idf with the +1 that keeps it positive for a term
            # appearing in more than half the corpus.
            idf = math.log(1 + (total - len(postings) + 0.5) / (len(postings) + 0.5))
            for position, frequency in postings.items():
                if allowed is not None and self.chunk_ids[position] not in allowed:
                    continue
                norm = 1 - B + B * (self._lengths[position] / self._average_length)
                scores[position] += idf * (frequency * (K1 + 1) / (frequency + K1 * norm))

        ranked = sorted(scores.items(), key=lambda item: (-item[1], self.chunk_ids[item[0]]))
        return [(self.chunk_ids[position], score) for position, score in ranked[:limit]]


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]], k: int = 60
) -> list[tuple[str, float]]:
    """Rank-based, so two incomparable score scales need no normalisation between them."""
    fused: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            fused[chunk_id] += 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda item: (-item[1], item[0]))


class Retriever:
    """Owns the lexical index and keeps it in step with the store.

    The store bumps a generation counter whenever its vectors change, so the BM25 index is
    rebuilt exactly when it is stale. Building it once at load would leave it describing a
    corpus that no longer exists after the first ingest.
    """

    def __init__(self, store: Store, embedder: EmbeddingBackend, rrf_k: int = 60) -> None:
        self._store = store
        self._embedder = embedder
        self._rrf_k = rrf_k
        self._index = Bm25Index([])
        self._generation = -1

    def _lexical_index(self) -> Bm25Index:
        if self._store.generation != self._generation:
            rows = self._store.connection.execute(
                "SELECT chunk_id, text FROM chunks ORDER BY chunk_id"
            ).fetchall()
            self._index = Bm25Index([(str(r["chunk_id"]), str(r["text"])) for r in rows])
            self._generation = self._store.generation
        return self._index

    def search(
        self,
        query: str,
        k: int = 6,
        collection: str | None = None,
        include_quarantined: bool = False,
    ) -> list[RetrievalResult]:
        """Retrieve, ranked and cited.

        Quarantined chunks are excluded by default but can be requested, because the UI has
        to be able to show the user *what* was blocked. Excluding them from the model prompt
        and hiding them from the person are different decisions; §5.6 wants the first only.
        """
        if not query.strip():
            return []

        with self._store.exclusive():
            # Scope first, retrieve second. Filtering after fusion makes the collection a
            # mask over the global top-N: ask for 6 from a small collection and you get
            # however many of the global top-20 happened to be in it, not the best 6.
            allowed = self._allowed_chunk_ids(collection)

            # Over-fetch from each retriever: fusion can only rank what it was given, and a
            # chunk ranked 8th by one and 1st by the other should still surface.
            depth = max(k * 4, 20)
            dense = self._dense(query, depth, allowed)
            lexical = [
                chunk_id for chunk_id, _ in self._lexical_index().search(query, depth, allowed)
            ]

            fused = reciprocal_rank_fusion([dense, lexical], self._rrf_k)
            ordered = _guarantee_top_hits(fused, [dense, lexical], k)
            results = self._hydrate(ordered, collection)
            if not include_quarantined:
                results = [result for result in results if not result.quarantined]
            return results[:k]

    def _dense(self, query: str, limit: int, allowed: set[str] | None = None) -> list[str]:
        matrix, chunk_ids = self._store.snapshot()
        if not chunk_ids:
            return []

        vector = self._embedder.embed([query])[0]
        # Both sides are L2-normalised, so the dot product is the cosine.
        scores = matrix @ vector
        if allowed is not None:
            # -inf rather than dropping rows, so a position still indexes into chunk_ids.
            scores = np.where(
                np.fromiter((c in allowed for c in chunk_ids), dtype=bool, count=len(chunk_ids)),
                scores,
                -np.inf,
            )
        # argpartition would be asymptotically better, but it still needs the k-slice sorted
        # and at a few thousand chunks the whole sort is tens of microseconds. Measured in
        # eval/, revisit if the corpus grows an order of magnitude.
        top = np.argsort(-scores)[:limit]
        return [chunk_ids[p] for p in top if np.isfinite(scores[p])]

    def _allowed_chunk_ids(self, collection: str | None) -> set[str] | None:
        if collection is None:
            return None
        rows = self._store.connection.execute(
            "SELECT dc.chunk_id FROM doc_chunks dc JOIN documents d ON d.doc_id = dc.doc_id "
            "WHERE d.collection = ?",
            (collection,),
        ).fetchall()
        return {str(row["chunk_id"]) for row in rows}

    def _hydrate(
        self, scored: Sequence[tuple[str, float]], collection: str | None
    ) -> list[RetrievalResult]:
        results: list[RetrievalResult] = []
        for chunk_id, score in scored:
            # The citation is drawn from a document in the requested collection. Without the
            # filter a chunk shared across collections cites whichever doc_id sorts lowest,
            # so a search scoped to one collection could name a file in another.
            row = self._store.connection.execute(
                "SELECT c.text, c.injection_severity, dc.filename, dc.locator_kind, dc.page, "
                "dc.section, dc.line_start, dc.line_end FROM chunks c "
                "JOIN doc_chunks dc ON dc.chunk_id = c.chunk_id "
                "JOIN documents d ON d.doc_id = dc.doc_id "
                "WHERE c.chunk_id = ? AND (? IS NULL OR d.collection = ?) "
                "ORDER BY dc.doc_id LIMIT 1",
                (chunk_id, collection, collection),
            ).fetchone()
            # A chunk swept between ranking and hydration is skipped rather than cited with
            # a placeholder. An uncitable result has no business in an answer.
            if row is None:
                continue
            span = span_from_row(row)
            severity = Severity(str(row["injection_severity"]))
            results.append(
                RetrievalResult(
                    chunk_id=chunk_id,
                    text=str(row["text"]),
                    span=span,
                    citation=span.render(),
                    score=round(float(score), 6),
                    injection_severity=severity,
                    quarantined=severity is Severity.HIGH,
                )
            )
        return results


def _guarantee_top_hits(
    fused: Sequence[tuple[str, float]], rankings: Sequence[Sequence[str]], k: int
) -> list[tuple[str, float]]:
    """Promote each retriever's own first choice into the returned window.

    RRF deliberately discards score magnitude — that is what lets it fuse a cosine with a
    BM25 score without inventing a shared scale. The cost is that it cannot tell "first
    because it is an exact rare-term match" from "first among a weak field": an identifier
    query where BM25 ranks one chunk 100x above the rest still loses to two topically
    similar chunks that both retrievers merely agree are plausible.

    Reserving one slot per retriever bounds that. Ordering is otherwise untouched, and at
    most two results are displaced.

    Placed at the *end* of the window, which is what "into the returned window" means and is
    not what this did: prepending put it at rank 1, so a chunk RRF ranked ninth was returned
    first, ahead of one both retrievers agreed on and with a lower `score` than the result
    below it. `results` is supposed to be ordered by `score` — a client that re-sorted got a
    different answer than the server presented, and a document needed to win one retriever's
    top slot for one query to become the leading citation.
    """
    ordered = list(fused)
    scores = dict(fused)
    present = {chunk_id for chunk_id, _ in ordered[:k]}

    # Decided against the window that *would* have been returned, then applied once. Applying
    # them one at a time makes each promotion displace the previous one out of the window.
    promoted: list[str] = []
    for ranking in rankings:
        if ranking and ranking[0] not in present and ranking[0] not in promoted:
            promoted.append(ranking[0])
    if not promoted:
        return ordered

    rest = [entry for entry in ordered if entry[0] not in promoted]
    keep = max(k - len(promoted), 0)
    tail = [(chunk_id, scores.get(chunk_id, 0.0)) for chunk_id in promoted]
    # The last slots of the window. A promoted hit that was outside the window necessarily
    # scores at or below the k-th, so putting it here also keeps `results` ordered by `score`.
    return [*rest[:keep], *tail, *rest[keep:]]
