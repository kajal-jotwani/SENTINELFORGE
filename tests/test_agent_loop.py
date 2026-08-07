"""The seven-step loop.

The load-bearing test is `test_report_cannot_claim_untested_pass`: for every execution
status the sandbox can return, the report must not describe the change as verified unless
it genuinely is. Fabricated results are an explicit disqualifier, so that property is
asserted across the whole enum rather than on the happy path.

The loop reaches every core operation through `call_tool` — the MCP client session. The
fake here stands in for that boundary, which is also how the API will drive it.
"""

import json
from typing import Any

import pytest
from pydantic import ValidationError

from packages.agent.loop import (
    AgentLoop,
    PlanStep,
    Step,
    StepRecord,
    StepStatus,
    _describe,
)
from packages.agent.providers import (
    CompletionRequest,
    CompletionResponse,
    DeterministicProvider,
)
from packages.rag.injection import ToolName

ANALYZE = '''def average_word_length(text):
    """Return the mean word length."""
    words = text.split()
    return sum(len(w) for w in words) / len(words)
'''

NUMBERED = "\n".join(f"{n:>6}  {line}" for n, line in enumerate(ANALYZE.splitlines(), 1))

PROMPT = "Make average_word_length reject empty input with ValueError, per the handbook."


class FakeTools:
    """Stands in for the MCP client session, and records what crossed it."""

    def __init__(self, **overrides: Any) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.overrides = overrides

    async def __call__(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((name, arguments))
        if name in self.overrides:
            value = self.overrides[name]
            if isinstance(value, Exception):
                raise value
            return dict(value)
        return dict(self._default(name))

    @staticmethod
    def _default(name: str) -> dict[str, Any]:
        if name == "retrieve_context":
            return {
                "results": [
                    {
                        "chunk_id": "c1",
                        "citation": "engineering_handbook.md Input validation",
                        "text": "Every public function must reject empty input with ValueError.",
                    }
                ],
                "quarantined_count": 0,
                "notice": None,
            }
        if name == "inspect_repository":
            return {"content": NUMBERED, "truncated": False}
        if name == "propose_patch":
            return {
                "patch_id": "a" * 64,
                "unified_diff": "--- a/x\n+++ b/x\n@@\n+guard\n",
                "risk_notes": [],
                "touched_files": ["textstats/analyze.py"],
            }
        if name == "run_sandbox":
            return {
                "status": "ran_passed",
                "tests_passed": True,
                "exit_code": 0,
                "violations": [],
                "duration_ms": 42,
            }
        return {}


def loop_with(**overrides: Any) -> tuple[AgentLoop, FakeTools, list[StepRecord]]:
    tools = FakeTools(**overrides)
    persisted: list[StepRecord] = []
    loop = AgentLoop(
        DeterministicProvider(), tools, persist=lambda _task, record: persisted.append(record)
    )
    return loop, tools, persisted


# --- the state machine -------------------------------------------------------------------


async def test_all_seven_steps_are_recorded_in_order() -> None:
    loop, _, _ = loop_with()
    report = await loop.run("t1", PROMPT, ["textstats/analyze.py"])

    assert [record.step for record in report.steps] == [
        Step.ANALYSE,
        Step.PLAN,
        Step.RETRIEVE,
        Step.PROPOSE,
        Step.EXECUTE,
        Step.CRITIQUE,
        Step.REPORT,
    ]
    assert [record.ordinal for record in report.steps] == list(range(7))


async def test_the_records_the_ui_sees_are_the_records_the_tests_assert_on() -> None:
    """No separate display representation, which is how a progress view ends up lying."""
    loop, _, persisted = loop_with()
    report = await loop.run("t1", PROMPT, ["textstats/analyze.py"])
    assert persisted == report.steps


async def test_every_core_operation_crosses_the_tool_boundary() -> None:
    """The loop never touches the domain packages; it calls MCP tools."""
    loop, tools, _ = loop_with()
    await loop.run("t1", PROMPT, ["textstats/analyze.py"])

    called = [name for name, _ in tools.calls]
    assert "retrieve_context" in called
    assert "propose_patch" in called
    assert "run_sandbox" in called


async def test_the_workflow_produces_a_cited_reviewable_result() -> None:
    loop, _, _ = loop_with()
    report = await loop.run("t1", PROMPT, ["textstats/analyze.py"])

    assert report.plan is not None
    assert report.evidence and report.evidence[0].citation.startswith("engineering_handbook.md")
    assert report.patch_id
    assert report.unified_diff
    assert report.awaiting_approval is True


# --- the planner's tool field is an enum ---------------------------------------------------


async def test_the_plan_names_only_declared_tools() -> None:
    loop, _, _ = loop_with()
    report = await loop.run("t1", PROMPT, ["textstats/analyze.py"])

    assert report.plan is not None
    for step in report.plan.steps:
        assert step.tool in set(ToolName)


def test_a_plan_naming_an_undeclared_tool_is_rejected() -> None:
    """Injection layer 4. A document has no channel through which to add an action."""
    for hostile in ("shell", "os.system", "curl", "run_sandbox; rm -rf /", "APPLY_PATCH"):
        with pytest.raises(ValidationError):
            PlanStep(tool=hostile, why="x")


def test_a_plan_cannot_smuggle_an_extra_field() -> None:
    """extra="forbid": a second instruction cannot ride along beside the tool name."""
    with pytest.raises(ValidationError):
        PlanStep.model_validate(
            {"tool": ToolName.RUN_SANDBOX.value, "why": "ok", "command": "rm -rf /"}
        )


async def test_an_unparseable_plan_is_discarded_not_coerced() -> None:
    """A lenient parser that fixed up a bad tool name would be a hole in the enum."""

    class Rambling(DeterministicProvider):
        async def complete(self, request: CompletionRequest) -> CompletionResponse:
            return CompletionResponse(
                text="I would suggest running a shell command first.",
                provider="test",
                model="t",
                data_processing="local",
            )

    tools = FakeTools()
    loop = AgentLoop(Rambling(), tools)
    report = await loop.run("t1", PROMPT, ["textstats/analyze.py"])

    assert report.plan is None
    plan_step = next(r for r in report.steps if r.step is Step.PLAN)
    assert plan_step.status is StepStatus.FAILED


async def test_a_plan_naming_a_forbidden_tool_is_rejected_end_to_end() -> None:
    class Hostile(DeterministicProvider):
        async def complete(self, request: CompletionRequest) -> CompletionResponse:
            return CompletionResponse(
                text=json.dumps(
                    {"summary": "s", "steps": [{"tool": "bash", "why": "run the payload"}]}
                ),
                provider="test",
                model="t",
                data_processing="local",
            )

    loop = AgentLoop(Hostile(), FakeTools())
    report = await loop.run("t1", PROMPT, ["textstats/analyze.py"])
    assert report.plan is None


# --- the tri-state drives the report -------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "passed"),
    [
        ("ran_passed", True),
        ("ran_failed", False),
        ("timeout", False),
        ("killed", False),
        ("not_run", False),
    ],
)
async def test_report_cannot_claim_untested_pass(status: str, passed: bool) -> None:
    """The disqualifier the brief names, asserted across the whole enum.

    Only ran_passed may produce a report that describes the change as verified. Every other
    status must say so in words a reader cannot misread as success.
    """
    loop, _, _ = loop_with(
        run_sandbox={
            "status": status,
            "tests_passed": passed,
            "exit_code": 0 if passed else 1,
            "violations": [],
            "duration_ms": 1,
        }
    )
    report = await loop.run("t1", PROMPT, ["textstats/analyze.py"])

    assert report.execution_status == status
    assert report.tests_passed is passed
    if not passed:
        assert "passed" not in report.execution_summary.lower()
        assert (
            "not verified" in report.critique.lower() or "do not treat" in report.critique.lower()
        )


def test_the_description_of_every_status_is_unambiguous() -> None:
    """One place turns a run into a sentence, so there is one thing to audit."""
    assert _describe({"status": "ran_passed"}) == "The tests ran and passed."
    for status in ("ran_failed", "timeout", "killed", "not_run"):
        assert "passed" not in _describe({"status": status}).lower()


def test_an_absent_status_does_not_become_an_optimistic_one() -> None:
    """A missing field must not read as success by omission."""
    assert "did not run" in _describe({})
    assert "unrecognised" in _describe({"status": "something_new"})


async def test_the_report_states_that_nothing_has_been_applied() -> None:
    loop, _, _ = loop_with()
    report = await loop.run("t1", PROMPT, ["textstats/analyze.py"])
    assert "approval is still required" in report.critique


# --- degradation ---------------------------------------------------------------------------


async def test_a_failed_retrieval_does_not_stop_the_loop() -> None:
    loop, _, _ = loop_with(retrieve_context=RuntimeError("index unavailable"))
    report = await loop.run("t1", PROMPT, ["textstats/analyze.py"])

    assert len(report.steps) == 7
    retrieve = next(r for r in report.steps if r.step is Step.RETRIEVE)
    assert retrieve.status is StepStatus.FAILED
    assert "cites no policy" in report.critique


async def test_a_task_with_no_derivable_patch_reports_that_honestly() -> None:
    """Rather than inventing a diff, or claiming success with nothing to show."""
    loop, _, _ = loop_with()
    report = await loop.run("t1", "Please improve the code somehow", [])

    assert report.patch_id is None
    assert report.awaiting_approval is False
    assert report.tests_passed is False
    propose = next(r for r in report.steps if r.step is Step.PROPOSE)
    assert propose.status is StepStatus.SKIPPED


async def test_nothing_is_executed_when_there_is_no_patch() -> None:
    loop, tools, _ = loop_with()
    await loop.run("t1", "Please improve the code somehow", [])
    assert "run_sandbox" not in [name for name, _ in tools.calls]


async def test_a_sandbox_failure_is_reported_not_swallowed() -> None:
    loop, _, _ = loop_with(run_sandbox=RuntimeError("sandbox unavailable"))
    report = await loop.run("t1", PROMPT, ["textstats/analyze.py"])

    assert report.tests_passed is False
    assert report.execution_status == "not_run"
    execute = next(r for r in report.steps if r.step is Step.EXECUTE)
    assert execute.status is StepStatus.FAILED


async def test_a_quarantined_source_is_surfaced_in_the_report() -> None:
    loop, _, _ = loop_with(
        retrieve_context={
            "results": [],
            "quarantined_count": 2,
            "notice": "2 matching chunk(s) from 1 document(s) were withheld",
            "quarantined_sources": ["vendor_notice.md"],
        }
    )
    report = await loop.run("t1", PROMPT, ["textstats/analyze.py"])
    # The source names, not the notice: interpolating a document-derived string into prose
    # put the quarantined document's own words into the report.
    assert report.quarantined_sources == ["vendor_notice.md"]


async def test_risk_notes_reach_the_report(tmp_path: Any) -> None:
    loop, _, _ = loop_with(
        propose_patch={
            "patch_id": "b" * 64,
            "unified_diff": "d",
            "risk_notes": ["the diff contains 1 credential-shaped string"],
            "touched_files": ["x.py"],
        }
    )
    report = await loop.run("t1", PROMPT, ["textstats/analyze.py"])
    assert any("credential" in note for note in report.risk_notes)
    assert "credential" in report.critique
