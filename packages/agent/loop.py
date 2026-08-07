"""The seven-step loop. A state machine, not a while-loop with a mega-prompt.

Each step has a typed input, a typed `StepRecord` output, and is persisted as it completes.
The user watches the same records the tests assert on — there is no separate "display"
representation that could drift from what actually happened, which is the usual way a
progress view ends up lying.

Two properties the design turns on, and both are types rather than instructions:

- **The planner's `tool` field is an enum.** Retrieved document text has no channel through
  which to introduce an action, so injection layer 4 holds here regardless of what any
  model was persuaded of.
- **The report renders from `ExecutionStatus`.** "tests passed" is emitted only for
  `RAN_PASSED`, so a report cannot claim a pass it was never given. Fabricated results are
  an explicit disqualifier, and a type is a stronger guarantee than a prompt.
"""

import json
import re
import time
from collections.abc import Awaitable, Callable
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from packages.core.types import Severity
from packages.rag.injection import ToolName

from .providers import CompletionRequest, Message, ModelProvider, Role


class Step(StrEnum):
    ANALYSE = "analyse"
    PLAN = "plan"
    RETRIEVE = "retrieve"
    PROPOSE = "propose_patch"
    EXECUTE = "sandbox_exec"
    CRITIQUE = "self_critique"
    REPORT = "final_report"


class StepStatus(StrEnum):
    OK = "ok"
    SKIPPED = "skipped"
    FAILED = "failed"


class StepRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    ordinal: int
    step: Step
    status: StepStatus
    summary: str
    payload: dict[str, Any] = Field(default_factory=dict)
    duration_ms: int = 0


class PlanStep(BaseModel):
    """Layer 4 of the injection defence, expressed as a schema.

    `tool` is an enum, so no string arriving from a document can widen the set of actions
    the executor will dispatch. `extra="forbid"` stops a second instruction riding along
    beside the tool name.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    tool: ToolName
    why: str = Field(min_length=1, max_length=300)


class Plan(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    summary: str = Field(min_length=1, max_length=1000)
    steps: list[PlanStep] = Field(min_length=1, max_length=10)


class Citation(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk_id: str
    citation: str
    text: str


class TaskReport(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    task_id: str
    prompt: str
    status: StepStatus
    plan: Plan | None = None
    evidence: list[Citation] = Field(default_factory=list)
    quarantined_sources: list[str] = Field(default_factory=list)
    patch_id: str | None = None
    unified_diff: str | None = None
    execution_status: str = "not_run"
    tests_passed: bool = False
    execution_summary: str = ""
    risk_notes: list[str] = Field(default_factory=list)
    critique: str = ""
    steps: list[StepRecord] = Field(default_factory=list)
    awaiting_approval: bool = False


ToolCaller = Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]]
Persist = Callable[[str, StepRecord], None]


PLAN_INSTRUCTION = (
    "Return ONLY a JSON object of the form "
    '{"summary": "...", "steps": [{"tool": "<one of: '
    + ", ".join(t.value for t in ToolName)
    + '>", "why": "..."}]}. '
    "Any other text will be discarded."
)


class AgentLoop:
    """Runs the seven steps. Every core operation goes through `call_tool`, which is the
    MCP client session — this module never touches the domain packages directly."""

    def __init__(
        self,
        provider: ModelProvider,
        call_tool: ToolCaller,
        *,
        persist: Persist | None = None,
    ) -> None:
        self._provider = provider
        self._call = call_tool
        self._persist = persist

    async def run(
        self, task_id: str, prompt: str, target_files: list[str] | None = None
    ) -> TaskReport:
        records: list[StepRecord] = []

        def record(
            step: Step,
            status: StepStatus,
            summary: str,
            payload: dict[str, Any] | None = None,
            started: float | None = None,
        ) -> StepRecord:
            entry = StepRecord(
                ordinal=len(records),
                step=step,
                status=status,
                summary=summary,
                payload=payload or {},
                duration_ms=int((time.monotonic() - started) * 1000) if started else 0,
            )
            records.append(entry)
            if self._persist is not None:
                self._persist(task_id, entry)
            return entry

        # 1. analyse -----------------------------------------------------------------
        started = time.monotonic()
        targets = target_files or []
        record(
            Step.ANALYSE,
            StepStatus.OK,
            "Task understood as a code change over "
            f"{len(targets) or 'an unknown number of'} file(s).",
            {"prompt": prompt, "target_files": targets},
            started,
        )

        # 2. plan --------------------------------------------------------------------
        started = time.monotonic()
        plan, plan_error = await self._plan(prompt)
        if plan is None:
            record(Step.PLAN, StepStatus.FAILED, plan_error or "no plan", {}, started)
        else:
            record(
                Step.PLAN,
                StepStatus.OK,
                plan.summary,
                {"steps": [step.model_dump(mode="json") for step in plan.steps]},
                started,
            )

        # 3. retrieve ----------------------------------------------------------------
        started = time.monotonic()
        evidence: list[Citation] = []
        quarantined: list[str] = []
        try:
            found = await self._call("retrieve_context", {"query": prompt, "k": 6})
            evidence = [
                Citation(
                    chunk_id=str(hit["chunk_id"]),
                    citation=str(hit["citation"]),
                    text=str(hit["text"]),
                )
                for hit in found.get("results", [])
            ]
            # The source names, not the notice. `quarantined_sources` is a list of filenames
            # the UI renders as data; the notice is prose, and interpolating a document-derived
            # string into it put the quarantined document's own words into the report.
            quarantined.extend(str(source) for source in found.get("quarantined_sources", []))
            record(
                Step.RETRIEVE,
                StepStatus.OK,
                f"{len(evidence)} cited passage(s); {found.get('quarantined_count', 0)} withheld.",
                {
                    "citations": [c.citation for c in evidence],
                    "quarantined_count": found.get("quarantined_count", 0),
                },
                started,
            )
        except Exception as exc:
            record(Step.RETRIEVE, StepStatus.FAILED, str(exc), {}, started)

        # 4. propose -----------------------------------------------------------------
        started = time.monotonic()
        patch_id: str | None = None
        diff: str | None = None
        risks: list[str] = []
        proposal_error: str | None = None
        candidate = await self._candidate_diff(prompt, targets)

        if candidate is None:
            proposal_error = (
                "No patch could be derived. The task may need a change this agent cannot "
                "make automatically; the evidence above is still cited for a human to act on."
            )
            record(Step.PROPOSE, StepStatus.SKIPPED, proposal_error, {}, started)
        else:
            try:
                proposed = await self._call(
                    "propose_patch",
                    {
                        "task": prompt,
                        "unified_diff": candidate,
                        "rationale": plan.summary if plan else prompt,
                        "target_files": targets,
                    },
                )
                patch_id = str(proposed["patch_id"])
                diff = str(proposed["unified_diff"])
                risks = [str(note) for note in proposed.get("risk_notes", [])]
                record(
                    Step.PROPOSE,
                    StepStatus.OK,
                    f"Patch touching {', '.join(proposed.get('touched_files', []))}.",
                    {"patch_id": patch_id, "risk_notes": risks},
                    started,
                )
            except Exception as exc:
                proposal_error = str(exc)
                record(Step.PROPOSE, StepStatus.FAILED, proposal_error, {}, started)

        # 5. execute -----------------------------------------------------------------
        started = time.monotonic()
        execution: dict[str, Any] = {"status": "not_run", "tests_passed": False}
        if patch_id is None:
            record(
                Step.EXECUTE,
                StepStatus.SKIPPED,
                "Nothing to run: no patch was proposed.",
                {},
                started,
            )
        else:
            try:
                execution = await self._call(
                    "run_sandbox",
                    {
                        "command": ["python", "-m", "pytest", "-q"],
                        "patch_id": patch_id,
                        "task_id": task_id,
                    },
                )
                record(
                    Step.EXECUTE,
                    StepStatus.OK if execution.get("tests_passed") else StepStatus.FAILED,
                    _describe(execution),
                    {
                        "status": execution.get("status"),
                        "exit_code": execution.get("exit_code"),
                        "violations": execution.get("violations", []),
                        "duration_ms": execution.get("duration_ms"),
                    },
                    started,
                )
            except Exception as exc:
                record(Step.EXECUTE, StepStatus.FAILED, str(exc), {}, started)

        # 6. self-critique -----------------------------------------------------------
        started = time.monotonic()
        critique = _critique(execution, risks, evidence, proposal_error)
        record(Step.CRITIQUE, StepStatus.OK, critique, {}, started)

        # 7. report ------------------------------------------------------------------
        started = time.monotonic()
        status = StepStatus.OK if patch_id and execution.get("tests_passed") else StepStatus.FAILED
        record(
            Step.REPORT,
            status,
            "Awaiting approval." if patch_id else "No change to approve.",
            {},
            started,
        )

        return TaskReport(
            task_id=task_id,
            prompt=prompt,
            status=status,
            plan=plan,
            evidence=evidence,
            quarantined_sources=quarantined,
            patch_id=patch_id,
            unified_diff=diff,
            # Straight from the sandbox. Never inferred, never defaulted to something
            # cheerier than what happened.
            execution_status=str(execution.get("status", "not_run")),
            tests_passed=bool(execution.get("tests_passed", False)),
            execution_summary=_describe(execution),
            risk_notes=risks,
            critique=critique,
            steps=records,
            awaiting_approval=patch_id is not None,
        )

    # --- steps ---------------------------------------------------------------------

    async def _plan(self, prompt: str) -> tuple[Plan | None, str | None]:
        """Ask for a plan and validate it against the schema.

        A response that does not validate is discarded rather than coerced. The enum is the
        defence, and a lenient parser that "fixed up" a bad tool name would be a hole in it.
        """
        response = await self._provider.complete(
            CompletionRequest(
                messages=[
                    Message(role=Role.SYSTEM, content=PLAN_INSTRUCTION),
                    Message(role=Role.USER, content=prompt),
                ]
            )
        )
        try:
            return Plan.model_validate(_extract_json(response.text)), None
        except (ValidationError, ValueError) as exc:
            return None, f"the planner did not return a valid plan: {exc}"

    async def _read_or_none(self, path: str) -> dict[str, Any] | None:
        try:
            return await self._call("inspect_repository", {"mode": "read", "path": path})
        except Exception:
            return None

    async def _candidate_diff(self, prompt: str, targets: list[str]) -> str | None:
        """Derive a diff for the task, or return None rather than inventing one."""
        from .patching import build
        from .providers import DeterministicProvider

        function = _function_name(prompt)
        if function is None:
            return None

        for path in targets or []:
            # A file the agent cannot read is one it cannot patch. Try the next target
            # rather than failing the whole task on one unreadable path.
            read = await self._read_or_none(path)
            if read is None:
                continue
            source = _strip_line_numbers(str(read.get("content") or ""))
            patched = DeterministicProvider.guard_patch(source, function)
            if patched is not None:
                return build(path, source, patched)
        return None


def _extract_json(text: str) -> dict[str, Any]:
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object in the response")
    parsed: dict[str, Any] = json.loads(text[start : end + 1])
    return parsed


_NUMBERED_LINE = re.compile(r"^\s*\d+\s{2}(?P<text>.*)$")


def _strip_line_numbers(numbered: str) -> str:
    """inspect_repository returns numbered lines for review; a diff needs the real text.

    Matched with an anchored pattern rather than by splitting on the first double space:
    the numbers are right-aligned, so a low line number is preceded by padding and a naive
    split lands inside it, silently returning the line unchanged.
    """
    lines = [
        match.group("text") if (match := _NUMBERED_LINE.match(line)) else line
        for line in numbered.splitlines()
    ]
    return "\n".join(lines) + "\n" if lines else ""


def _function_name(prompt: str) -> str | None:
    import re

    match = re.search(r"\b([a-z_][a-z0-9_]{3,})\s*\(", prompt) or re.search(
        r"\b([a-z_][a-z0-9_]*_[a-z0-9_]+)\b", prompt
    )
    return match.group(1) if match else None


def _describe(execution: dict[str, Any]) -> str:
    """The only place a run is turned into a sentence, so there is one thing to audit.

    Rendered from the status enum. Nothing here can say "passed" for a status that is not
    RAN_PASSED, and there is no branch in which an absent status becomes an optimistic one.
    """
    status = str(execution.get("status", "not_run"))
    return {
        "ran_passed": "The tests ran and passed.",
        "ran_failed": "The tests ran and failed.",
        "timeout": "The run exceeded its time limit and was stopped; the tests did not complete.",
        "killed": "The run hit a resource limit and was killed; the tests did not complete.",
        "not_run": "The tests did not run, so nothing is known about whether they pass.",
    }.get(status, f"The run finished with an unrecognised status ({status}).")


def _critique(
    execution: dict[str, Any],
    risks: list[str],
    evidence: list[Citation],
    proposal_error: str | None,
) -> str:
    notes: list[str] = []

    if proposal_error:
        notes.append(proposal_error)
    if not evidence:
        notes.append("No supporting passage was retrieved, so this change cites no policy.")
    if not execution.get("tests_passed", False):
        notes.append(_describe(execution) + " Do not treat this change as verified.")
    else:
        notes.append("The change was executed in an isolated copy and its tests passed there.")
    if execution.get("violations"):
        notes.append(f"Sandbox violations were recorded: {', '.join(execution['violations'])}.")
    notes.extend(risks)
    notes.append("Nothing has been written to the repository; approval is still required.")
    return " ".join(notes)


SEVERITY_FOR_STATUS = {
    "ran_passed": Severity.LOW,
    "ran_failed": Severity.MEDIUM,
    "timeout": Severity.MEDIUM,
    "killed": Severity.HIGH,
    "not_run": Severity.LOW,
}
