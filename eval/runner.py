"""Retrieval evaluation: recall@1/3/5 and MRR against a committed floor.

`make eval` runs this, and `make check` runs `make eval`. Below the floor it exits non-zero,
so a retrieval regression fails the build rather than turning up mid-demo.

It builds its own index in a temporary database from `sample_data/`, using whatever embedder
the environment configures. That means the number it prints is the number the deployment
would get with the same weights — not a number from a fixture that resembles the corpus.

    uv run python -m eval.runner            # table, then pass/fail against the floor
    uv run python -m eval.runner --json     # the same numbers, for CI to keep
"""

import argparse
import json
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from packages.core.config import get_settings
from packages.core.errors import ProviderUnavailableError
from packages.rag.embeddings import build_backend
from packages.rag.retrieval import Retriever
from packages.rag.service import RagService
from packages.rag.store import Store

REPO_ROOT = Path(__file__).resolve().parent.parent
QUESTIONS = Path(__file__).resolve().parent / "questions.yaml"
SAMPLE_DATA = REPO_ROOT / "sample_data"
DEPTH = 5


@dataclass
class Outcome:
    id: str
    question: str
    expected: list[str]
    retrieved: list[str]

    @property
    def rank(self) -> int | None:
        """1-based rank of the first correct source, or None if it never appeared."""
        for position, filename in enumerate(self.retrieved, start=1):
            if any(filename.endswith(candidate) for candidate in self.expected):
                return position
        return None

    def recall_at(self, k: int) -> float:
        rank = self.rank
        return 1.0 if rank is not None and rank <= k else 0.0

    @property
    def reciprocal_rank(self) -> float:
        rank = self.rank
        return 1.0 / rank if rank is not None else 0.0


def build_index(database: str) -> Retriever:
    """Index `sample_data/` exactly the way the server does at startup."""
    settings = get_settings()
    embedder = build_backend(settings)
    store = Store(database, dim=embedder.dim)
    rag = RagService(store, embedder)

    for collection, directory in (("docs", SAMPLE_DATA / "docs"), ("repo", SAMPLE_DATA / "repo")):
        for path in sorted(directory.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            try:
                rag.ingest(str(path.relative_to(directory)), path.read_bytes(), collection)
            except Exception as exc:
                print(f"  skipped {path.name}: {exc}", file=sys.stderr)

    return Retriever(store, embedder, rrf_k=settings.rrf_k)


def evaluate(retriever: Retriever, questions: list[dict[str, Any]]) -> list[Outcome]:
    outcomes = []
    for entry in questions:
        # Quarantined chunks stay excluded: the number should describe what a user can
        # actually be shown, not what the index happens to contain.
        results = retriever.search(entry["question"], k=DEPTH)
        outcomes.append(
            Outcome(
                id=entry["id"],
                question=entry["question"],
                expected=list(entry["expect_any_of"]),
                retrieved=[result.span.filename for result in results],
            )
        )
    return outcomes


def summarise(outcomes: list[Outcome]) -> dict[str, float]:
    count = len(outcomes) or 1
    return {
        "recall_at_1": sum(o.recall_at(1) for o in outcomes) / count,
        "recall_at_3": sum(o.recall_at(3) for o in outcomes) / count,
        "recall_at_5": sum(o.recall_at(5) for o in outcomes) / count,
        "mrr": sum(o.reciprocal_rank for o in outcomes) / count,
    }


def meets_floor(scores: dict[str, float], floor: dict[str, float]) -> bool:
    """The gate itself, separated from printing it.

    Both output modes call this. When `--json` decided its own exit code it returned 0
    unconditionally, so the machine-readable mode — the one CI would use — was the only one
    that never failed on a regression.

    Driven from `floor` rather than from `scores`, so a metric named in `questions.yaml` that
    nothing computes is a failure rather than a line nobody notices is missing. A floor is a
    committed promise; a typo in one should not quietly stop being enforced.
    """
    return all(scores.get(metric, -1.0) >= float(minimum) for metric, minimum in floor.items())


def report(outcomes: list[Outcome], scores: dict[str, float], floor: dict[str, float]) -> bool:
    print(f"\n  {'question':<28} {'rank':>5}  first hit")
    print(f"  {'-' * 28} {'-' * 5}  {'-' * 40}")
    for outcome in outcomes:
        rank = outcome.rank
        print(
            f"  {outcome.id:<28} {rank if rank else '—':>5}  "
            f"{outcome.retrieved[0] if outcome.retrieved else '(nothing retrieved)'}"
        )

    print()
    for metric, value in scores.items():
        minimum = float(floor.get(metric, 0.0))
        print(
            f"  {metric:<14} {value:.3f}   floor {minimum:.3f}   "
            f"{'ok' if value >= minimum else 'BELOW'}"
        )

    misses = [outcome.id for outcome in outcomes if outcome.rank is None]
    if misses:
        print(f"\n  never retrieved: {', '.join(misses)}")
    return meets_floor(scores, floor)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="print the metrics as JSON")
    parser.add_argument(
        "--require-model",
        action="store_true",
        help="fail if no embedding model is available, instead of reporting it and skipping",
    )
    arguments = parser.parse_args()

    specification = yaml.safe_load(QUESTIONS.read_text())
    questions = specification["questions"]
    if len(questions) < 8:
        print(f"the gate requires at least 8 questions; found {len(questions)}", file=sys.stderr)
        return 1

    try:
        with tempfile.TemporaryDirectory() as directory:
            retriever = build_index(str(Path(directory) / "eval.db"))
            outcomes = evaluate(retriever, questions)
    except ProviderUnavailableError as exc:
        # A missing model is an environment problem, not a retrieval regression, and failing
        # a developer's `make check` over it teaches them to ignore this gate. CI passes
        # `--require-model` so the one place that must never skip does not.
        print(f"\nretrieval evaluation skipped: {exc.message}\n  {exc.hint}\n", file=sys.stderr)
        return 1 if arguments.require_model else 0

    scores = summarise(outcomes)
    floor = specification["floor"]
    if arguments.json:
        passed = meets_floor(scores, floor)
        print(
            json.dumps(
                {"questions": len(questions), **scores, "floor": floor, "passed": passed}, indent=2
            )
        )
        # The same gate as the table. The exit code is the whole point of a gate, and a
        # `--json` run that always returned 0 was a green CI step for a failing eval.
        return 0 if passed else 1

    print(f"\nretrieval evaluation — {len(questions)} questions, top {DEPTH}")
    passed = report(outcomes, scores, floor)
    print()
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
