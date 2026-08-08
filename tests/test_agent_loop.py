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
    PatchAuthor,
    PlanStep,
    Step,
    StepRecord,
    StepStatus,
    _describe,
    _fenced_python,
    _function_name,
    _usable_source,
)
from packages.agent.providers import (
    CompletionRequest,
    CompletionResponse,
    DeterministicProvider,
    Processing,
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


# --- model-written patches ------------------------------------------------------------------
#
# The AST transform handles one shape of change: insert an empty-input guard. With a provider
# configured the diff comes from the model instead, and the interesting cases are all the ways
# a model's reply is not usable — so the property under test is that the loop degrades to the
# AST path rather than writing whatever came back.


class ScriptedProvider:
    """A model-backed provider. Not a `DeterministicProvider` subclass, which is what makes
    the loop route the patch step through it."""

    data_processing: Processing = "local"
    name = "scripted"
    model = "scripted-v1"

    def __init__(self, reply: str | Exception) -> None:
        self._reply = reply
        self.prompts: list[str] = []

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        joined = "\n".join(message.content for message in request.messages)
        self.prompts.append(joined)
        # The planner is a separate call with a separate schema; leave it working so these
        # tests exercise the patch step rather than failing one step earlier.
        if '"summary"' in joined and '"steps"' in joined:
            return await DeterministicProvider().complete(request)
        if isinstance(self._reply, Exception):
            raise self._reply
        return CompletionResponse(
            text=self._reply, provider=self.name, model=self.model, data_processing="local"
        )


def loop_backed_by(reply: str | Exception) -> tuple[AgentLoop, FakeTools, ScriptedProvider]:
    provider = ScriptedProvider(reply)
    tools = FakeTools()
    return AgentLoop(provider, tools), tools, provider


def proposed_diff(tools: FakeTools) -> str:
    return str(next(args for name, args in tools.calls if name == "propose_patch")["unified_diff"])


REWRITTEN = '''def average_word_length(text):
    """Return the mean word length."""
    if not text.strip():
        raise ValueError("text must not be empty")
    words = text.split()
    return sum(len(w) for w in words) / len(words)
'''


async def test_a_configured_model_writes_the_diff() -> None:
    loop, tools, _ = loop_backed_by(f"Here you go:\n\n```python\n{REWRITTEN}```\n")
    report = await loop.run("t1", PROMPT, ["textstats/analyze.py"])

    assert report.patch_id is not None
    diff = proposed_diff(tools)
    # The model's wording, which the AST transform would never produce.
    assert 'raise ValueError("text must not be empty")' in diff
    assert "text.strip()" in diff


async def test_the_patch_prompt_carries_no_retrieved_evidence() -> None:
    """Invariant 6 on the one path that writes code. The retrieved handbook text is in the
    fake's `retrieve_context` reply; it must not appear in what the model was asked."""
    loop, _, provider = loop_backed_by(f"```python\n{REWRITTEN}```")
    await loop.run("t1", PROMPT, ["textstats/analyze.py"])

    patch_prompt = provider.prompts[-1]
    assert "Every public function must reject empty input" not in patch_prompt
    assert "engineering_handbook.md" not in patch_prompt


@pytest.mark.parametrize(
    ("reply", "why"),
    [
        ("no code fence here at all", "a reply with no fenced block"),
        ("```python\ndef broken(:\n```", "a reply that does not parse"),
        (f"```python\n{ANALYZE}```", "a reply identical to the original"),
        ("```python\n\n```", "an empty block"),
    ],
)
async def test_an_unusable_reply_falls_back_to_the_ast_transform(reply: str, why: str) -> None:
    loop, tools, _ = loop_backed_by(reply)
    report = await loop.run("t1", PROMPT, ["textstats/analyze.py"])

    assert report.patch_id is not None, f"{why} should not lose the patch"
    # The AST transform's exact wording, which none of the replies above contain.
    assert 'raise ValueError("text must not be empty")' in proposed_diff(tools)


async def test_a_reply_that_drops_a_definition_is_refused() -> None:
    """The common long-file failure: the model abbreviates the tail. Accepting that would
    turn a one-line request into a deletion the reviewer has to notice."""
    truncated = "def average_word_length(text):\n    return 0\n"
    both = ANALYZE + "\n\ndef top_words(text):\n    return []\n"
    assert _usable_source(both, truncated) is None
    # The same file with a body change and nothing dropped is accepted, so the check above
    # is refusing the deletion rather than refusing every edit.
    assert _usable_source(both, both.replace("return []", 'return ["a"]')) is not None


async def test_a_provider_failure_is_not_a_task_failure() -> None:
    """A free-tier rate limit mid-demo degrades to the AST path instead of failing."""
    loop, tools, _ = loop_backed_by(RuntimeError("429 rate limited"))
    report = await loop.run("t1", PROMPT, ["textstats/analyze.py"])

    assert report.patch_id is not None
    assert 'raise ValueError("text must not be empty")' in proposed_diff(tools)


async def test_a_model_lifts_the_requirement_that_the_prompt_name_a_function() -> None:
    """Without a model the AST transform needs a target to aim at, so a prompt naming no
    function produces nothing. With one, it does not."""
    vague = "Reject blank strings before dividing."
    assert _function_name(vague) is None

    without_model, _, _ = loop_with()
    assert (await without_model.run("t1", vague, ["textstats/analyze.py"])).patch_id is None

    with_model, _, _ = loop_backed_by(f"```python\n{REWRITTEN}```")
    assert (await with_model.run("t2", vague, ["textstats/analyze.py"])).patch_id is not None


def test_the_largest_fenced_block_wins() -> None:
    """A model that shows the changed lines first and the file second would otherwise have
    the snippet written to disk as the whole file."""
    reply = f"```python\nif not text:\n    raise ValueError('x')\n```\n```python\n{ANALYZE}```"
    assert _fenced_python(reply) == ANALYZE


def test_a_missing_trailing_newline_is_restored() -> None:
    """difflib renders a missing final newline as `\\ No newline at end of file`, which then
    has to survive `git apply`. Cheaper to normalise here."""
    updated = _usable_source(ANALYZE, ANALYZE.replace("words = ", "parts = ").rstrip("\n"))
    assert updated is not None and updated.endswith("\n")


async def test_the_report_says_which_engine_wrote_the_patch() -> None:
    """The fallback is silent by design, so the attribution is the only way to tell a
    model-written patch from the AST transform standing in for one."""
    written, _, _ = loop_backed_by(f"```python\n{REWRITTEN}```")
    report = await written.run("t1", PROMPT, ["textstats/analyze.py"])
    propose = next(r for r in report.steps if r.step is Step.PROPOSE)
    assert propose.payload["patch_author"] == PatchAuthor.MODEL.value

    declined, _, _ = loop_backed_by(RuntimeError("429 rate limited"))
    report = await declined.run("t2", PROMPT, ["textstats/analyze.py"])
    propose = next(r for r in report.steps if r.step is Step.PROPOSE)
    assert propose.payload["patch_author"] == PatchAuthor.FALLBACK.value
    assert "unusable" in propose.summary

    no_model, _, _ = loop_with()
    report = await no_model.run("t3", PROMPT, ["textstats/analyze.py"])
    propose = next(r for r in report.steps if r.step is Step.PROPOSE)
    assert propose.payload["patch_author"] == PatchAuthor.TRANSFORM.value


def test_every_patch_author_has_a_description() -> None:
    """The summary interpolates it, so a new member without one is a KeyError at runtime."""
    assert all(author.description for author in PatchAuthor)


# --- the two ways the reply reader got it wrong ---------------------------------------------


def test_a_file_containing_backticks_is_not_truncated_at_them() -> None:
    """Found by review. The closing delimiter was unanchored, so a file with three backticks
    in it — a docstring showing a fenced example, which this repo has — ended the block
    early. The prefix parses and keeps every definition name, so nothing downstream notices:
    the diff just deletes the tail."""
    file_with_fence = (
        'def show() -> str:\n    """Usage:\n\n    ```\n    show()\n    ```\n    """\n'
        "    return LABEL\n\n\nLABEL = 'x'\n"
    )
    reply = f"```python\n{file_with_fence}```\n"
    assert _fenced_python(reply) == file_with_fence


def test_prose_longer_than_the_code_does_not_win() -> None:
    """Longest-that-parses, not longest. Otherwise a chatty model's explanation, fenced as
    output, is what gets written to disk."""
    prose = "```\n" + ("this is not python at all and it is very long. " * 12) + "\n```\n"
    reply = prose + f"```python\n{ANALYZE}```"
    assert _fenced_python(reply) == ANALYZE


def test_a_reply_differing_only_in_its_final_newline_is_not_a_change() -> None:
    """Found by review. It used to be accepted, `build` returned an empty diff, and
    `propose_patch` failed the step — losing the AST fallback to a non-difference."""
    assert _usable_source(ANALYZE, ANALYZE.rstrip("\n")) is None


async def test_a_newline_only_reply_still_yields_the_ast_patch() -> None:
    loop, tools, _ = loop_backed_by(f"```python\n{ANALYZE.rstrip(chr(10))}\n```")
    report = await loop.run("t1", PROMPT, ["textstats/analyze.py"])

    assert report.patch_id is not None
    assert 'raise ValueError("text must not be empty")' in proposed_diff(tools)
    propose = next(r for r in report.steps if r.step is Step.PROPOSE)
    assert propose.payload["patch_author"] == PatchAuthor.FALLBACK.value
