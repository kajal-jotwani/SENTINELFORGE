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

import ast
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


class PatchAuthor(StrEnum):
    """Which engine actually produced the diff.

    Recorded rather than inferred, because with a provider configured there are two of them
    and the fallback is silent by design. A run where the model was called and its reply was
    thrown away looks identical to one where no model was configured, unless the report says
    which happened — and "the model wrote this" is exactly the kind of claim this system is
    supposed to be able to prove.
    """

    MODEL = "model"
    TRANSFORM = "ast_transform"
    FALLBACK = "ast_transform_after_model_declined"
    NONE = "none"

    @property
    def description(self) -> str:
        return {
            PatchAuthor.MODEL: "written by the configured model",
            PatchAuthor.TRANSFORM: "derived from the AST; no model configured",
            PatchAuthor.FALLBACK: "the model's reply was unusable, so this is the AST transform",
            PatchAuthor.NONE: "no patch",
        }[self]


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

# The patch prompt deliberately does NOT include retrieved evidence. The task and the file
# being edited are its only inputs, so a poisoned document cannot reach the step that writes
# code — invariant 6 holds on this path without needing the model to cooperate.
PATCH_INSTRUCTION = (
    "You are editing exactly one file in a Python repository.\n"
    "Return the COMPLETE updated file inside a single ```python fenced block. "
    "No prose, no explanation, no diff — the whole file as it should be written to disk.\n"
    "Make the smallest change that satisfies the task. Preserve every existing import, "
    "function and docstring you were not asked to change. The result must be valid "
    "Python 3.12. If the current code already satisfies the task, return it unchanged."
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
        candidate, author = await self._candidate_diff(prompt, targets)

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
                    f"Patch touching {', '.join(proposed.get('touched_files', []))} "
                    f"({author.description}).",
                    {"patch_id": patch_id, "risk_notes": risks, "patch_author": author.value},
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

    async def _candidate_diff(
        self, prompt: str, targets: list[str]
    ) -> tuple[str | None, PatchAuthor]:
        """Derive a diff for the task, or return None rather than inventing one.

        Two sources, in order. A configured model rewrites the file and its answer is
        accepted only if it survives `_usable_source`; if there is no model, or the model
        returns something unusable, the AST guard transform is tried instead. The fallback
        is what keeps the deployed demo working when a free-tier rate limit fires mid-run.

        The `PatchAuthor` comes back with the diff because the fallback is otherwise
        invisible, and an unattributed patch is the one claim in this report a reviewer
        could not check.
        """
        from .patching import build
        from .providers import DeterministicProvider

        function = _function_name(prompt)
        model_writes_patches = not isinstance(self._provider, DeterministicProvider)
        # Without a model the AST transform is the only source, and it needs a function to
        # aim at. With one, the prompt no longer has to name a function for this to work.
        if function is None and not model_writes_patches:
            return None, PatchAuthor.NONE

        for path in targets or []:
            # A file the agent cannot read is one it cannot patch. Try the next target
            # rather than failing the whole task on one unreadable path.
            read = await self._read_or_none(path)
            if read is None:
                continue
            source = _strip_line_numbers(str(read.get("content") or ""))

            if model_writes_patches:
                patched = await self._model_patch(prompt, path, source)
                if patched is not None:
                    return build(path, source, patched), PatchAuthor.MODEL

            if function is not None:
                patched = DeterministicProvider.guard_patch(source, function)
                if patched is not None:
                    author = PatchAuthor.FALLBACK if model_writes_patches else PatchAuthor.TRANSFORM
                    return build(path, source, patched), author
        return None, PatchAuthor.NONE

    async def _model_patch(self, prompt: str, path: str, source: str) -> str | None:
        """Ask the configured provider to rewrite the file. Returns None on any doubt.

        A provider failure is not a task failure: the caller falls back to the AST
        transform, which is why this swallows the error rather than raising it. What it
        must not do is hide that the fallback happened — that is what `PatchAuthor` is for.
        """
        try:
            response = await self._provider.complete(
                CompletionRequest(
                    messages=[
                        Message(role=Role.SYSTEM, content=PATCH_INSTRUCTION),
                        Message(
                            role=Role.USER,
                            content=f"File: {path}\n\n```python\n{source}```\n\nTask: {prompt}",
                        ),
                    ],
                    max_tokens=4000,
                )
            )
        except Exception:
            return None
        fenced = _fenced_python(response.text)
        return _usable_source(source, fenced) if fenced is not None else None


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


# Both delimiters are anchored to the start of a line, because a file can legitimately
# contain three backticks — this module does — and an unanchored closing delimiter ends the
# block there. The truncated prefix still parses and still holds every definition name, so
# nothing downstream catches it: the diff just silently deletes the tail of the file.
_FENCE = re.compile(r"^```[A-Za-z0-9_+-]*[ \t]*\n(.*?)^```", re.M | re.S)


def _fenced_python(text: str) -> str | None:
    """The best fenced block in a model's reply, or None.

    Longest *among those that parse*, rather than longest outright. A model that shows the
    changed lines first and the whole file second would otherwise get the snippet written to
    disk; a model whose prose happens to be longer than its code would get the prose. If
    nothing parses the longest block is returned anyway, so `_usable_source` rejects it and
    the caller falls back rather than this function deciding on its own.
    """
    blocks: list[str] = _FENCE.findall(text)
    if not blocks:
        return None
    parseable = [block for block in blocks if _parses(block)]
    return max(parseable or blocks, key=len)


def _parses(source: str) -> bool:
    try:
        ast.parse(source)
    except (SyntaxError, ValueError):
        return False
    return True


def _definitions(tree: ast.AST) -> set[str]:
    return {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
    }


def _usable_source(source: str, updated: str) -> str | None:
    """Accept a model's rewrite only if it is safe to turn into a diff.

    Four conditions, and every one of them exists because a model failing this way is more
    likely than a model succeeding maliciously: the reply has to parse as Python, it has to
    differ from the original, and it must not have dropped a definition the file already
    had — the common failure is a model that abbreviates the tail of a long file. None of
    this makes the change *correct*; the sandbox run and the human approval do that. It
    makes the change reviewable instead of destructive.
    """
    # Normalised before the comparison, not after. A reply identical to the original but for
    # its final newline is not a change, and letting it through produces an empty unified
    # diff that `propose_patch` rejects — losing the AST fallback to a difference that is not
    # one.
    updated = updated if updated.endswith("\n") else updated + "\n"
    if not updated.strip() or updated == source:
        return None
    try:
        before, after = ast.parse(source), ast.parse(updated)
    except SyntaxError:
        return None
    if _definitions(before) - _definitions(after):
        return None
    return updated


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
