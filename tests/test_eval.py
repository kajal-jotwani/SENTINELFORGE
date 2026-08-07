"""The retrieval gate itself.

`make check` runs `make eval`, so this is a build gate — and a gate nobody has watched fail
is not a gate. These check the arithmetic, that a below-floor score really exits non-zero,
and that the question set is not quietly vacuous: a floor of zero, an `expect_any_of` naming
a file that is not in the corpus, or a question whose answer cannot be retrieved by anyone
all look like a passing eval.

The scored run itself is `make eval`, because it needs the embedding weights.
"""

import json
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from eval.runner import DEPTH, Outcome, report, summarise

REPO_ROOT = Path(__file__).resolve().parent.parent
SPECIFICATION = yaml.safe_load((REPO_ROOT / "eval" / "questions.yaml").read_text())
QUESTIONS = SPECIFICATION["questions"]
FLOOR = SPECIFICATION["floor"]

CORPUS = {
    str(path.relative_to(directory))
    for directory in (REPO_ROOT / "sample_data" / "docs", REPO_ROOT / "sample_data" / "repo")
    for path in directory.rglob("*")
    if path.is_file() and "__pycache__" not in path.parts
}


# --- the question set ------------------------------------------------------------------------


def test_the_set_meets_the_mandate() -> None:
    """The gate asks for at least 8 questions with expected sources."""
    assert len(QUESTIONS) >= 8
    assert len({entry["id"] for entry in QUESTIONS}) == len(QUESTIONS), "duplicate ids"
    for entry in QUESTIONS:
        assert entry["question"].strip().endswith("?")
        assert entry["expect_any_of"], f"{entry['id']} expects nothing"


@pytest.mark.parametrize("entry", QUESTIONS, ids=lambda entry: entry["id"])
def test_every_expected_source_is_actually_in_the_corpus(entry: dict[str, Any]) -> None:
    """A question expecting a file that does not exist can never be answered, so it either
    fails forever or — worse — gets quietly deleted to make the number go up."""
    for name in (str(candidate) for candidate in entry["expect_any_of"]):
        assert any(path.endswith(name) for path in CORPUS), f"{name} is not in sample_data"


@pytest.mark.parametrize(
    ("question_id", "answer_terms"),
    [
        # The words the passage uses that a question quoting its own answer would contain.
        ("subprocess-launching", ["argument list", "shell", "injection"]),
        ("incident-root-cause", ["zerodivision", "average_word_length", "empty"]),
    ],
)
def test_two_questions_share_no_vocabulary_with_their_answer(
    question_id: str, answer_terms: list[str]
) -> None:
    """A set where every question quotes its own passage measures BM25 and nothing else.

    These two are the ones that make the number mean something: they can only be answered by
    a retriever that matched on sense rather than on words.
    """
    question = next(entry["question"] for entry in QUESTIONS if entry["id"] == question_id).lower()
    overlapping = [term for term in answer_terms if term in question]
    assert not overlapping, f"{question_id} quotes its own answer: {overlapping}"


# --- the floor -------------------------------------------------------------------------------


def test_the_floor_is_not_vacuous() -> None:
    """All zeros passes anything, which is the shape a gate rots into."""
    assert set(FLOOR) == {"recall_at_1", "recall_at_3", "recall_at_5", "mrr"}
    assert all(value > 0.3 for value in FLOOR.values())
    assert FLOOR["recall_at_1"] <= FLOOR["recall_at_3"] <= FLOOR["recall_at_5"]


def test_a_score_below_the_floor_fails_the_build(capsys: pytest.CaptureFixture[str]) -> None:
    """The gate, watched failing. Every question misses, so every metric is zero."""
    outcomes = [
        Outcome(id=entry["id"], question=entry["question"], expected=["nowhere.md"], retrieved=[])
        for entry in QUESTIONS
    ]
    assert report(outcomes, summarise(outcomes), FLOOR) is False
    assert "BELOW" in capsys.readouterr().out


def test_the_json_mode_fails_the_build_on_a_regression(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`--json` is the mode CI runs, and it used to `return 0` without consulting the floor:
    a retrieval regression printed its own zeroes and the step went green.

    Driven through `main` rather than through the arithmetic, because the exit code is what
    was wrong — `summarise` was right all along.
    """
    from eval import runner

    def missing_everything(_retriever: Any, questions: list[dict[str, Any]]) -> list[Outcome]:
        return [
            Outcome(id=e["id"], question=e["question"], expected=["nowhere.md"], retrieved=[])
            for e in questions
        ]

    monkeypatch.setattr(runner, "build_index", lambda _database: None)
    monkeypatch.setattr(runner, "evaluate", missing_everything)
    monkeypatch.setattr(sys, "argv", ["runner", "--json"])

    assert runner.main() == 1, "--json reported a zero-recall run as a passing build"

    printed = json.loads(capsys.readouterr().out)
    assert printed["passed"] is False
    assert printed["recall_at_1"] == 0.0
    assert printed["floor"] == FLOOR, "the number it was judged against belongs in the output"


def test_the_json_mode_still_succeeds_on_a_good_run(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The other half: a gate that always fails is no more useful than one that never does."""
    from eval import runner

    def perfect(_retriever: Any, questions: list[dict[str, Any]]) -> list[Outcome]:
        return [
            Outcome(
                id=e["id"],
                question=e["question"],
                expected=[str(e["expect_any_of"][0])],
                retrieved=[str(e["expect_any_of"][0])],
            )
            for e in questions
        ]

    monkeypatch.setattr(runner, "build_index", lambda _database: None)
    monkeypatch.setattr(runner, "evaluate", perfect)
    monkeypatch.setattr(sys, "argv", ["runner", "--json"])

    assert runner.main() == 0
    assert json.loads(capsys.readouterr().out)["passed"] is True


def test_a_perfect_score_passes(capsys: pytest.CaptureFixture[str]) -> None:
    outcomes = [
        Outcome(
            id=entry["id"],
            question=entry["question"],
            expected=[str(entry["expect_any_of"][0])],
            retrieved=[str(entry["expect_any_of"][0])],
        )
        for entry in QUESTIONS
    ]
    assert report(outcomes, summarise(outcomes), FLOOR) is True
    capsys.readouterr()


# --- the arithmetic --------------------------------------------------------------------------


def test_rank_matches_on_a_path_suffix_not_a_bare_name() -> None:
    """`textstats/analyze.py` and `analyze.py` are the same file; `my_analyze.py` is not."""
    outcome = Outcome(
        id="x",
        question="q",
        expected=["textstats/analyze.py"],
        retrieved=["README.md", "textstats/analyze.py"],
    )
    assert outcome.rank == 2
    assert Outcome(id="x", question="q", expected=["analyze.py"], retrieved=["my_analyze.py"]).rank


def test_recall_and_mrr_agree_with_the_rank() -> None:
    third = Outcome(id="x", question="q", expected=["a.md"], retrieved=["b.md", "c.md", "a.md"])
    assert third.rank == 3
    assert (third.recall_at(1), third.recall_at(3), third.recall_at(5)) == (0.0, 1.0, 1.0)
    assert third.reciprocal_rank == pytest.approx(1 / 3)

    missed = Outcome(id="x", question="q", expected=["a.md"], retrieved=["b.md"])
    assert missed.rank is None
    assert missed.recall_at(5) == 0.0
    assert missed.reciprocal_rank == 0.0


def test_a_hit_below_the_reported_depth_cannot_be_counted() -> None:
    """The runner retrieves `DEPTH` results, so recall@5 is the deepest honest metric."""
    assert DEPTH == 5
    assert max(int(name.rsplit("_", 1)[1]) for name in FLOOR if name.startswith("recall")) <= DEPTH
