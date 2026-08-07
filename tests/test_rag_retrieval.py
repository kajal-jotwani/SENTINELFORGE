"""Retrieval tests.

The claim under test is the one that justifies fusing two retrievers: dense misses exact
identifiers, lexical misses paraphrase, and the fusion recovers both. So the tests drive
each failure mode directly rather than asserting that a fused list is non-empty.

The dense side uses a topic embedder: texts are placed on named axes, so "how much memory
can it use" and "address space is capped" are genuinely near each other without needing the
real model's weights. That isolates the *mechanism*. Whether potion-base-8M actually places
those two phrases together is a question about the model, and #30 measures it.
"""

import hashlib
from collections.abc import Sequence
from typing import ClassVar

import numpy as np
import pytest

from packages.core.types import Severity
from packages.rag.embeddings import Vectors, l2_normalise
from packages.rag.retrieval import (
    Bm25Index,
    Retriever,
    _guarantee_top_hits,
    reciprocal_rank_fusion,
    tokenise,
)
from packages.rag.service import RagService
from packages.rag.store import Store

TOPICS = ["memory", "network", "approval", "parsing"]
DIM = len(TOPICS)

MEMORY_DOC = (
    "limits.md",
    b"# Address space\n\nThe worker's address space is capped before it starts, so an "
    b"allocation past the cap fails inside the child rather than taking the host down.\n",
)
IDENTIFIER_DOC = (
    "policy.py",
    b"RLIMIT_NPROC = 64\n\n\ndef apply_limits():\n    return {'processes': RLIMIT_NPROC}\n",
)
NETWORK_DOC = (
    "egress.md",
    b"# Egress\n\nOutbound connections from the worker are refused by an injected socket "
    b"guard, and no network binary appears in the command allowlist at all.\n",
)
APPROVAL_DOC = (
    "approval.md",
    b"# Consent\n\nWriting to the real repository requires a token issued against one exact "
    b"diff, consumed once, and expiring shortly after it is granted.\n",
)


class TopicEmbedder:
    """Places text on named topic axes so 'near in meaning' is something the test controls."""

    name = "topic"
    dim = DIM

    CUES: ClassVar[dict[str, tuple[str, ...]]] = {
        "memory": ("memory", "address", "space", "allocation", "cap", "capped", "ram"),
        "network": ("network", "socket", "outbound", "egress", "connection", "connections"),
        "approval": ("approval", "token", "consent", "approve", "diff", "repository"),
        "parsing": ("parse", "parsing", "chunk", "citation", "span"),
    }

    def embed(self, texts: Sequence[str]) -> Vectors:
        if not texts:
            return np.zeros((0, DIM), dtype=np.float32)
        rows = []
        for text in texts:
            terms = set(tokenise(text))
            row = [float(len(terms & set(self.CUES[topic]))) for topic in TOPICS]
            if not any(row):
                # No topic cue: an arbitrary direction seeded by the text, which is what a
                # static model actually does with an out-of-vocabulary identifier. Returning
                # a constant here would make every cue-less text identical to every other,
                # handing the dense arm a perfect match for exactly the query it should miss.
                seed = int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)
                row = list(np.random.default_rng(seed).random(DIM) * 0.05)
            rows.append(row)
        return l2_normalise(np.asarray(rows, dtype=np.float32))


@pytest.fixture
def corpus(store_db: str) -> Retriever:
    store = Store(store_db, dim=DIM)
    embedder = TopicEmbedder()
    service = RagService(store, embedder)
    for filename, body in (MEMORY_DOC, IDENTIFIER_DOC, NETWORK_DOC, APPROVAL_DOC):
        service.ingest(filename, body)
    return Retriever(store, embedder)


# --- tokenisation -----------------------------------------------------------------------


def test_identifiers_survive_tokenisation() -> None:
    """Splitting RLIMIT_NPROC into two tokens is the failure lexical search exists to stop."""
    assert "rlimit_nproc" in tokenise("the RLIMIT_NPROC ceiling")


def test_punctuation_is_dropped_but_digits_are_kept() -> None:
    assert tokenise("limit=192, cap: 64!") == ["limit", "192", "cap", "64"]


# --- BM25 -------------------------------------------------------------------------------


def test_bm25_ranks_the_document_containing_the_rare_term_first() -> None:
    index = Bm25Index(
        [
            ("a", "the sandbox enforces a limit on processes"),
            ("b", "RLIMIT_NPROC caps the process count at 64"),
            ("c", "documents are parsed into chunks with citations"),
        ]
    )
    assert index.search("RLIMIT_NPROC", 3)[0][0] == "b"


def test_bm25_prefers_rare_terms_over_common_ones() -> None:
    """Without idf, a term appearing everywhere would dominate the ranking."""
    index = Bm25Index(
        [
            ("a", "sandbox sandbox sandbox limit"),
            ("b", "sandbox RLIMIT_NPROC"),
            ("c", "sandbox policy"),
            ("d", "sandbox workspace"),
        ]
    )
    assert index.search("sandbox RLIMIT_NPROC", 4)[0][0] == "b"


def test_bm25_saturates_term_frequency() -> None:
    """k1 bounds the payoff of repetition; otherwise keyword stuffing wins every query."""
    index = Bm25Index([("a", "limit " * 50), ("b", "limit")])
    scores = dict(index.search("limit", 2))
    assert scores["a"] < 4 * scores["b"]


def test_bm25_normalises_by_document_length() -> None:
    """b=0.75: one hit in a short document beats one hit buried in a long one."""
    index = Bm25Index([("short", "memory limit"), ("long", "memory limit " + "filler " * 200)])
    assert index.search("memory limit", 2)[0][0] == "short"


def test_bm25_on_an_empty_index_returns_nothing() -> None:
    assert Bm25Index([]).search("anything", 5) == []


def test_bm25_ties_break_deterministically() -> None:
    index = Bm25Index([("b", "limit"), ("a", "limit")])
    assert [chunk_id for chunk_id, _ in index.search("limit", 2)] == ["a", "b"]


# --- RRF --------------------------------------------------------------------------------


def test_rrf_rewards_agreement_over_one_strong_opinion() -> None:
    """Second on both lists beats first on one and absent from the other.

    That is the property worth having: two retrievers with opposite blind spots agreeing is
    stronger evidence than one being confident alone.
    """
    fused = dict(reciprocal_rank_fusion([["solo", "both"], ["other", "both"]], k=60))
    assert fused["both"] > fused["solo"] == fused["other"]


def test_rrf_ties_when_two_chunks_swap_the_same_ranks() -> None:
    """b at ranks 2,3 and c at 3,2 are genuinely equal evidence; the tie is not a bug."""
    fused = dict(reciprocal_rank_fusion([["a", "b", "c"], ["a", "c", "b"]], k=60))
    assert fused["a"] > fused["b"]
    assert fused["b"] == fused["c"]


def test_rrf_needs_no_score_normalisation() -> None:
    """It consumes ranks. A cosine and a BM25 score share no scale, so this is the point."""
    assert reciprocal_rank_fusion([["x"]], k=60) == [("x", 1 / 61)]


def test_rrf_surfaces_a_chunk_only_one_retriever_found() -> None:
    fused = dict(reciprocal_rank_fusion([["a", "b"], ["z"]], k=60))
    assert fused["z"] > fused["b"]


# --- the acceptance criterion -----------------------------------------------------------


def test_identifier_query_finds_the_code_dense_search_would_miss(corpus: Retriever) -> None:
    """A static embedding says almost nothing about an out-of-vocabulary identifier."""
    results = corpus.search("RLIMIT_NPROC", k=3)
    assert results[0].span.filename == "policy.py"


PARAPHRASE = "maximum RAM ceiling"


def test_paraphrase_query_finds_the_passage_sharing_no_terms(corpus: Retriever) -> None:
    """The target says "address space is capped"; the query says "maximum RAM ceiling"."""
    results = corpus.search(PARAPHRASE, k=3)
    assert results[0].span.filename == "limits.md"
    # Self-verifying: if the fixture ever shares a term, this stops being a paraphrase test
    # and quietly becomes a lexical one that happens to pass.
    assert not set(tokenise(PARAPHRASE)) & set(tokenise(results[0].text))


def test_both_query_shapes_work_against_one_index(corpus: Retriever) -> None:
    """The claim is that fusing covers both failure modes, not that either alone does."""
    assert corpus.search("RLIMIT_NPROC", k=1)[0].span.filename == "policy.py"
    assert corpus.search("outbound connections refused", k=1)[0].span.filename == "egress.md"


# --- result contract --------------------------------------------------------------------


def test_results_carry_a_renderable_citation(corpus: Retriever) -> None:
    for result in corpus.search("approval token", k=3):
        assert result.citation == result.span.render()
        assert result.span.filename
        assert result.citation.startswith(result.span.filename)


def test_results_report_the_stored_injection_severity(corpus: Retriever) -> None:
    """§5.6 badges quarantined sources in the UI from this field, so it must be read live."""
    store = corpus._store
    chunk_id = store.snapshot()[1][0]
    with store.transaction() as conn:
        conn.execute(
            "UPDATE chunks SET injection_severity = 'high' WHERE chunk_id = ?", (chunk_id,)
        )

    query = "memory limit worker approval"
    assert not [r for r in corpus.search(query, k=8) if r.chunk_id == chunk_id], (
        "a high-severity chunk reached the default result set"
    )

    shown = [
        r for r in corpus.search(query, k=8, include_quarantined=True) if r.chunk_id == chunk_id
    ]
    assert shown, "the chunk under test was not retrievable even when asked for"
    assert shown[0].injection_severity is Severity.HIGH
    assert shown[0].quarantined is True


def test_results_are_ordered_by_descending_score(corpus: Retriever) -> None:
    scores = [r.score for r in corpus.search("memory limit", k=4)]
    assert scores == sorted(scores, reverse=True)


def test_k_is_respected(corpus: Retriever) -> None:
    assert len(corpus.search("memory limit worker", k=2)) == 2


def test_empty_query_returns_nothing(corpus: Retriever) -> None:
    assert corpus.search("   ", k=5) == []


def test_no_duplicate_chunks_in_one_result_set(corpus: Retriever) -> None:
    """Both retrievers rank the same chunk; fusion must merge it, not list it twice."""
    results = corpus.search("memory address space cap", k=6)
    assert len({r.chunk_id for r in results}) == len(results)


# --- staying in step with the index ------------------------------------------------------


def test_lexical_index_reflects_a_document_added_after_the_first_search(
    store_db: str,
) -> None:
    """Building the index once at load leaves it describing a corpus that no longer exists."""
    store = Store(store_db, dim=DIM)
    embedder = TopicEmbedder()
    service = RagService(store, embedder)
    retriever = Retriever(store, embedder)

    service.ingest(*MEMORY_DOC)
    assert [r.span.filename for r in retriever.search("RLIMIT_NPROC", k=3)] == ["limits.md"]

    service.ingest(*IDENTIFIER_DOC)
    assert retriever.search("RLIMIT_NPROC", k=3)[0].span.filename == "policy.py"


def test_deleted_document_stops_being_retrievable(store_db: str) -> None:
    store = Store(store_db, dim=DIM)
    embedder = TopicEmbedder()
    service = RagService(store, embedder)
    retriever = Retriever(store, embedder)

    result = service.ingest(*IDENTIFIER_DOC)
    assert retriever.search("RLIMIT_NPROC", k=3)

    service.delete(result.doc_id)
    assert [
        r for r in retriever.search("RLIMIT_NPROC", k=3) if r.span.filename == "policy.py"
    ] == []


def test_collection_filter_excludes_other_collections(store_db: str) -> None:
    store = Store(store_db, dim=DIM)
    embedder = TopicEmbedder()
    service = RagService(store, embedder)
    service.ingest(*IDENTIFIER_DOC, collection="repo")
    service.ingest(*NETWORK_DOC, collection="docs")
    retriever = Retriever(store, embedder)

    assert all(
        r.span.filename == "policy.py" for r in retriever.search("the", k=5, collection="repo")
    )
    assert all(
        r.span.filename == "egress.md" for r in retriever.search("the", k=5, collection="docs")
    )


def test_searching_an_empty_index_returns_nothing(store_db: str) -> None:
    store = Store(store_db, dim=DIM)
    assert Retriever(store, TopicEmbedder()).search("anything", k=5) == []


# --- fusion has to be doing the work ----------------------------------------------------

DISTRACTORS = [
    (
        f"note{n}.md",
        f"# Memory note {n}\n\nThe address space cap and the allocation ceiling "
        f"are described here in variation {n}, along with process limit background.\n".encode(),
    )
    for n in range(8)
]


@pytest.fixture
def realistic(store_db: str) -> Retriever:
    """A corpus with enough topical distractors that fusion is actually load-bearing.

    With four documents both retrievers agree on everything and either one alone passes.
    """
    store = Store(store_db, dim=DIM)
    embedder = TopicEmbedder()
    service = RagService(store, embedder)
    for filename, body in (MEMORY_DOC, IDENTIFIER_DOC, NETWORK_DOC, APPROVAL_DOC, *DISTRACTORS):
        service.ingest(filename, body)
    return Retriever(store, embedder)


def test_identifier_survives_a_corpus_full_of_topical_distractors(realistic: Retriever) -> None:
    """The failure this guards: RRF discards score magnitude by design.

    BM25 ranks the identifier chunk first by a ~100x margin, but plain RRF weighs that
    exactly as much as any dense rank-1, so eight plausible-looking chunks that both arms
    half-agree on push the only correct answer out of the window.
    """
    results = realistic.search("RLIMIT_NPROC memory cap", k=3)
    assert "policy.py" in [r.span.filename for r in results]


def test_dense_alone_cannot_satisfy_the_acceptance_criterion(realistic: Retriever) -> None:
    """If this passes, the identifier test above is not testing fusion."""
    dense_only = realistic._dense("RLIMIT_NPROC memory cap", 3)
    spans = [realistic._store.span_for(chunk_id) for chunk_id in dense_only]
    assert "policy.py" not in [s.filename for s in spans if s]


def test_lexical_alone_cannot_satisfy_the_acceptance_criterion(realistic: Retriever) -> None:
    lexical = realistic._lexical_index().search(PARAPHRASE, 3)
    spans = [realistic._store.span_for(chunk_id) for chunk_id, _ in lexical]
    assert "limits.md" not in [s.filename for s in spans if s]


def test_collection_filter_returns_the_best_k_from_that_collection(store_db: str) -> None:
    """Filtering after fusion makes the collection a mask over the global top-N.

    Ask for 5 from a small collection and you get however many of the global top-20 landed
    in it, not the best 5 that collection has.
    """
    store = Store(store_db, dim=DIM)
    embedder = TopicEmbedder()
    service = RagService(store, embedder)
    for filename, body in DISTRACTORS:
        service.ingest(filename, body, collection="docs")
    for n in range(5):
        service.ingest(
            f"src{n}.py",
            f"MEMORY_CAP_{n} = 192\n\n\ndef limits_{n}():\n    return MEMORY_CAP_{n}\n".encode(),
            collection="repo",
        )

    results = Retriever(store, embedder).search("memory cap limit", k=5, collection="repo")
    assert len(results) == 5, f"asked for 5 from repo, got {len(results)} of 5 available"
    assert all(r.span.filename.endswith(".py") for r in results)


def test_citation_never_names_a_document_outside_the_requested_collection(
    store_db: str,
) -> None:
    """A chunk shared across collections must not surface the other collection's filename."""
    store = Store(store_db, dim=DIM)
    embedder = TopicEmbedder()
    service = RagService(store, embedder)
    shared = b"# Shared\n\nIdentical guidance text present in both trees of the project.\n"
    for n in range(6):
        service.ingest(f"public{n}.md", shared.replace(b"Shared", f"S{n}".encode()), "docs")
        service.ingest(f"secret{n}.md", shared.replace(b"Shared", f"S{n}".encode()), "repo")

    results = Retriever(store, embedder).search("identical guidance text", k=6, collection="repo")
    assert results
    assert all(r.span.filename.startswith("secret") for r in results), [
        r.span.filename for r in results
    ]


def test_lexical_index_tracks_chunk_text_not_only_the_vector_matrix(store_db: str) -> None:
    """The generation counter is derived from committed writes, not from a caller remembering.

    Keyed on the vector reload instead, a writer that edits chunk text without touching
    vectors would leave BM25 answering from text that no longer exists.
    """
    store = Store(store_db, dim=DIM)
    embedder = TopicEmbedder()
    service = RagService(store, embedder)
    service.ingest("notes.md", b"# Notes\n\nthe alpha marker appears exactly here\n")
    retriever = Retriever(store, embedder)
    assert retriever._lexical_index().search("alpha", 3)

    chunk_id = store.snapshot()[1][0]
    with store.transaction() as conn:
        conn.execute(
            "UPDATE chunks SET text = 'the omega marker replaced it' WHERE chunk_id = ?",
            (chunk_id,),
        )

    assert retriever._lexical_index().search("alpha", 3) == []
    assert retriever._lexical_index().search("omega", 3)


def test_a_promoted_hit_lands_in_the_window_rather_than_at_the_top() -> None:
    """The docstring said "into the returned window … ordering otherwise untouched"; the code
    prepended, so a chunk RRF ranked ninth came back first — ahead of one both retrievers
    agreed on, and with a lower `score` than the result below it.

    `results` is presented as ordered by `score`, so a client that re-sorted got a different
    answer than the server showed. And a document needed to win one retriever's top slot for
    one query to become the leading citation.
    """
    fused = [(f"c{index}", 0.05 - index * 0.001) for index in range(6)]
    promoted = _guarantee_top_hits(fused, [["dense_only"], ["lexical_only"]], k=6)

    # And the case that broke the first two attempts: one retriever's top-1 is *inside* the
    # window already, so it is never promoted — and truncating the fused list to make room
    # for the other one dropped it, defeating the whole point of the function.
    both = _guarantee_top_hits(
        [("a", 0.9), ("b", 0.8), ("c", 0.7), ("d", 0.6)], [["c"], ["z"]], k=3
    )
    assert [chunk_id for chunk_id, _ in both][:3] == ["a", "c", "z"]
    assert [score for _, score in both[:3]] == sorted(
        (score for _, score in both[:3]), reverse=True
    )

    identifiers = [chunk_id for chunk_id, _ in promoted]
    assert identifiers[:4] == ["c0", "c1", "c2", "c3"], "the agreed-on hits were displaced"
    assert identifiers[4:6] == ["dense_only", "lexical_only"], "both promotions must fit"

    scores = [score for _, score in promoted[:6]]
    assert scores == sorted(scores, reverse=True), f"results are not ordered by score: {scores}"
