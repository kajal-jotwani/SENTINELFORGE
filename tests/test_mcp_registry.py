"""Registry tests.

The acceptance criterion for #9 is that *every* tool has a timeout, asserted by walking the
registry rather than by checking each tool. That form of test keeps holding as tools 1-7 are
added in #10, #20 and #21 — including for tools nobody has written yet.
"""

import asyncio
import json
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict, ValidationError

from packages.core.errors import (
    ErrorCode,
    InternalError,
    InvalidInputError,
    OperationTimeoutError,
    PolicyViolationError,
)
from packages.mcp_server import registry, server
from packages.mcp_server.registry import REGISTRY, invoke, tool


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid")

    value: int
    label: str = "x"


class Output(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doubled: int


@pytest.fixture
def scratch() -> Any:
    """Registers throwaway tools and removes them, so the real registry is not mutated."""
    added: list[str] = []

    def register(
        name: str, handler: Any, timeout_s: float = 5.0, out: type[BaseModel] = Output
    ) -> str:
        tool(
            name,
            description=f"test tool {name}",
            timeout_s=timeout_s,
            input_model=Input,
            output_model=out,
        )(handler)
        added.append(name)
        return name

    yield register
    for name in added:
        REGISTRY.pop(name, None)


# --- the acceptance criterion -----------------------------------------------------------


def test_every_registered_tool_has_a_positive_timeout() -> None:
    """Applied in one place so a tool cannot be added without one."""
    assert REGISTRY
    for name, spec in REGISTRY.items():
        assert spec.timeout_s > 0, f"{name} has no timeout"


def test_every_tool_input_forbids_unknown_fields() -> None:
    """Invariant #7. Silently ignoring a field is how a caller gets a result for a request
    it did not make."""
    for name, spec in REGISTRY.items():
        assert spec.input_model.model_config.get("extra") == "forbid", name


def test_every_tool_has_a_description_a_client_can_act_on() -> None:
    for name, spec in REGISTRY.items():
        assert len(spec.description) > 20, name


def test_advertised_schema_is_generated_from_the_validating_model() -> None:
    """Hand-written schemas drift from the code that enforces them; generated ones cannot."""
    for spec in REGISTRY.values():
        assert spec.input_schema() == spec.input_model.model_json_schema()
        assert spec.output_schema() == spec.output_model.model_json_schema()


# --- validation -------------------------------------------------------------------------


async def test_valid_input_reaches_the_handler(scratch: Any) -> None:
    async def handler(payload: Input) -> Output:
        return Output(doubled=payload.value * 2)

    scratch("t_ok", handler)
    assert await invoke("t_ok", {"value": 21}) == {"doubled": 42}


async def test_unknown_field_is_rejected_with_a_hint_naming_it(scratch: Any) -> None:
    async def handler(payload: Input) -> Output:
        return Output(doubled=0)

    scratch("t_extra", handler)
    with pytest.raises(InvalidInputError) as excinfo:
        await invoke("t_extra", {"value": 1, "surprise": True})
    assert "surprise" in excinfo.value.hint


async def test_missing_field_hint_says_which_one(scratch: Any) -> None:
    async def handler(payload: Input) -> Output:
        return Output(doubled=0)

    scratch("t_missing", handler)
    with pytest.raises(InvalidInputError) as excinfo:
        await invoke("t_missing", {})
    assert "value" in excinfo.value.hint


async def test_unknown_tool_lists_the_ones_that_exist() -> None:
    with pytest.raises(InvalidInputError) as excinfo:
        await invoke("no_such_tool", {})
    assert "ping" in excinfo.value.hint


# --- timeouts ---------------------------------------------------------------------------


async def test_a_slow_tool_returns_a_structured_timeout_not_a_hang(scratch: Any) -> None:
    async def handler(payload: Input) -> Output:
        await asyncio.sleep(5)
        return Output(doubled=0)

    scratch("t_slow", handler, timeout_s=0.05)
    with pytest.raises(OperationTimeoutError) as excinfo:
        await invoke("t_slow", {"value": 1})
    assert excinfo.value.code is ErrorCode.TIMEOUT
    assert excinfo.value.retryable is True


async def test_the_timeout_actually_cancels_the_handler(scratch: Any) -> None:
    """A timeout that returns while the work continues is a leak, not a limit."""
    cancelled = asyncio.Event()

    async def handler(payload: Input) -> Output:
        try:
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return Output(doubled=0)

    scratch("t_cancel", handler, timeout_s=0.05)
    with pytest.raises(OperationTimeoutError):
        await invoke("t_cancel", {"value": 1})
    assert cancelled.is_set()


def test_a_tool_cannot_be_registered_without_a_positive_timeout() -> None:
    with pytest.raises(ValueError):
        tool("t_zero", description="d", timeout_s=0, input_model=Input, output_model=Output)


def test_a_duplicate_name_is_refused() -> None:
    """Two tools with one name means the advertised schema describes whichever won."""
    with pytest.raises(ValueError):
        tool("ping", description="d", timeout_s=1, input_model=Input, output_model=Output)


# --- errors -----------------------------------------------------------------------------


async def test_a_domain_error_passes_through_with_its_own_code(scratch: Any) -> None:
    async def handler(payload: Input) -> Output:
        raise PolicyViolationError("denied by policy", hint="use an allowlisted command")

    scratch("t_policy", handler)
    with pytest.raises(PolicyViolationError) as excinfo:
        await invoke("t_policy", {"value": 1})
    assert excinfo.value.hint == "use an allowlisted command"


async def test_an_unexpected_exception_becomes_internal_and_leaks_nothing(
    scratch: Any,
) -> None:
    """A stack trace in a tool response is a disclosure the client can do nothing with."""

    async def handler(payload: Input) -> Output:
        raise RuntimeError("connection string postgres://user:hunter2@db/app")

    scratch("t_boom", handler)
    with pytest.raises(InternalError) as excinfo:
        await invoke("t_boom", {"value": 1})

    envelope = excinfo.value.mcp_envelope()
    assert "hunter2" not in json.dumps(envelope)
    assert "hunter2" in (excinfo.value.detail or ""), "detail should still reach the log"


async def test_a_handler_returning_the_wrong_shape_fails_here_not_at_the_client(
    scratch: Any,
) -> None:
    """The advertised schema stays honest because a violation is caught before it ships."""

    async def handler(payload: Input) -> Any:
        return {"unrelated": "not the declared shape"}

    scratch("t_shape", handler, out=Output)
    with pytest.raises(InternalError):
        await invoke("t_shape", {"value": 1})


async def test_every_error_envelope_has_the_four_documented_fields(scratch: Any) -> None:
    async def handler(payload: Input) -> Output:
        raise PolicyViolationError("no", hint="do this instead")

    scratch("t_env", handler)
    with pytest.raises(PolicyViolationError) as excinfo:
        await invoke("t_env", {"value": 1})
    assert set(excinfo.value.mcp_envelope()) == {"code", "message", "hint", "retryable"}


# --- transport --------------------------------------------------------------------------


async def test_the_server_renders_a_failure_as_a_structured_tool_result() -> None:
    """is_error plus a parseable body, rather than an exception the client cannot see."""
    result = await server._call_tool(None, _params("ping", {"unknown": 1}))

    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["code"] == ErrorCode.INVALID_INPUT.value
    assert json.loads(result.content[0].text)["hint"]  # type: ignore[union-attr]


async def test_a_successful_call_carries_both_text_and_structured_content() -> None:
    result = await server._call_tool(None, _params("ping", {"echo": "hi"}))

    assert result.is_error is False
    assert result.structured_content == {
        "server": "sentinelforge",
        "version": "0.1.0",
        "echo": "hi",
    }
    assert json.loads(result.content[0].text) == result.structured_content  # type: ignore[union-attr]


async def test_listed_tools_match_the_registry() -> None:
    listed = await server._list_tools(None, None)
    assert {t.name for t in listed.tools} == set(REGISTRY)
    assert [t.name for t in listed.tools] == sorted(REGISTRY)


def _params(name: str, arguments: dict[str, Any]) -> Any:
    import mcp.types as types

    return types.CallToolRequestParams(name=name, arguments=arguments)


def test_ping_input_rejects_an_oversized_echo() -> None:
    from packages.mcp_server.tools import PingInput

    with pytest.raises(ValidationError):
        PingInput(echo="x" * 500)


def test_the_registry_module_holds_no_domain_import() -> None:
    """The decorator must stay usable by any tool; a domain import here would couple them."""
    from pathlib import Path

    source = registry.__file__
    assert source is not None
    text = Path(source).read_text()
    for forbidden in ("packages.rag", "packages.sandbox", "packages.agent"):
        assert forbidden not in text


# --- background work a failing tool leaves behind --------------------------------------------


async def test_a_tool_that_fails_before_it_starts_leaves_no_task_running(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`run_task` starts a pump task so progress notifications go out in order, and it used
    to build the provider *after* that. A ProviderUnavailableError then propagated with the
    pump already scheduled and no `finally` reached, so it parked on an empty queue for the
    life of the process, holding the Reporter and the session behind it.

    Measured before the fix: five failed calls, five pending tasks.
    """
    from packages.agent import providers
    from packages.core.config import Settings
    from packages.core.errors import ProviderUnavailableError, SentinelError
    from packages.mcp_server import context as context_module

    class NoProvider:
        settings = Settings(_env_file=None)

    def unavailable(_settings: Any) -> Any:
        raise ProviderUnavailableError("no provider", hint="set DEFAULT_PROVIDER=deterministic")

    monkeypatch.setattr(context_module, "get_context", NoProvider)
    monkeypatch.setattr(providers, "build_provider", unavailable)

    before = set(asyncio.all_tasks())
    with pytest.raises(SentinelError) as excinfo:
        await invoke("run_task", {"task_id": "t1", "prompt": "hello", "target_files": []})
    assert excinfo.value.code is ErrorCode.PROVIDER_UNAVAILABLE

    leaked = [task for task in asyncio.all_tasks() - before if not task.done()]
    assert leaked == [], f"{len(leaked)} task(s) still running after the tool failed"


class _FakeSession:
    """A session whose `send_progress_notification` behaves however a test needs it to."""

    def __init__(self, behaviour: str) -> None:
        self.behaviour = behaviour
        self.sent = 0

    async def send_progress_notification(self, **_kwargs: Any) -> None:
        self.sent += 1
        if self.behaviour == "raise":
            raise ConnectionResetError("the client went away mid-run")
        if self.behaviour == "block":
            await asyncio.Event().wait()


def _stub_the_loop(monkeypatch: pytest.MonkeyPatch, steps: int = 7) -> None:
    """Replace the agent loop with one that only records steps.

    What is under test is the pump's error and cancellation discipline, and a real loop would
    bring an embedder, a provider and a repository along to prove nothing about it.
    """
    from packages.agent import loop as loop_module
    from packages.agent import providers
    from packages.agent.loop import Step, StepRecord, StepStatus, TaskReport
    from packages.mcp_server import context as context_module

    class FakeLoop:
        def __init__(self, _provider: Any, _call: Any, persist: Any) -> None:
            self._persist = persist

        async def run(self, task_id: str, prompt: str, _targets: list[str]) -> TaskReport:
            records = [
                StepRecord(ordinal=ordinal, step=Step.ANALYSE, status=StepStatus.OK, summary="done")
                for ordinal in range(steps)
            ]
            for record in records:
                self._persist(task_id, record)
            return TaskReport(task_id=task_id, prompt=prompt, status=StepStatus.OK, steps=records)

    monkeypatch.setattr(loop_module, "AgentLoop", FakeLoop)
    monkeypatch.setattr(providers, "build_provider", lambda _settings: object())
    monkeypatch.setattr(context_module, "get_context", lambda: type("C", (), {"settings": None}))


def _reporting(behaviour: str) -> Any:
    from packages.mcp_server import progress

    session = _FakeSession(behaviour)
    binding = progress.reporting(
        type("Ctx", (), {"session": session})(), {"progress_token": "t"}, 7.0
    )
    return session, binding


async def test_a_client_that_disconnected_does_not_discard_the_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The pump only reports on the run; it must not decide its outcome.

    A client that closes the stream mid-run makes `send_progress_notification` raise, and
    `finally: await pumping` re-raised that in place of a report the loop had already spent
    up to three minutes producing. When the loop failed for its own reasons it was worse: the
    transport error replaced the exception an operator needed to see.
    """
    from packages.mcp_server import tools

    _stub_the_loop(monkeypatch)
    session, binding = _reporting("raise")
    with binding:
        result = await tools.run_task(
            tools.RunTaskInput(task_id="t1", prompt="Describe it.", target_files=[])
        )

    assert session.sent >= 1, "the pump never tried to send, so this proves nothing"
    assert len(result.report.steps) == 7


async def test_a_blocked_progress_channel_cannot_hold_the_result_hostage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`invoke`'s timeout has already fired by the time this `finally` runs, so an unbounded
    `await pumping` hung past it and produced no envelope at all — the tool simply never
    returned."""
    from packages.mcp_server import tools

    _stub_the_loop(monkeypatch)
    monkeypatch.setattr(tools, "PUMP_DRAIN_S", 0.2)
    session, binding = _reporting("block")
    with binding:
        result = await asyncio.wait_for(
            tools.run_task(
                tools.RunTaskInput(task_id="t1", prompt="Describe it.", target_files=[])
            ),
            timeout=10,
        )

    assert session.sent == 1, "the first send should have parked, blocking the rest"
    assert len(result.report.steps) == 7


async def test_cancelling_a_run_still_cancels_it_while_the_pump_is_draining(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Swallowing the cancellation to protect the report protects it too well.

    `invoke`'s deadline arrives as a cancellation, and a drain that catches it and returns
    normally hands back a successful result for work that was stopped — the tool reporting a
    run it did not finish. Bounded and swallowed applies to the pump's own failures only.
    """
    from packages.mcp_server import tools

    _stub_the_loop(monkeypatch)
    monkeypatch.setattr(tools, "PUMP_DRAIN_S", 30.0)
    _session, binding = _reporting("block")

    async def call() -> Any:
        with binding:
            return await tools.run_task(
                tools.RunTaskInput(task_id="t1", prompt="Describe it.", target_files=[])
            )

    running = asyncio.create_task(call())
    await asyncio.sleep(0.05)  # let it reach the drain
    running.cancel()

    with pytest.raises(asyncio.CancelledError):
        await running
    assert running.cancelled(), "the cancellation was absorbed and reported as a result"
