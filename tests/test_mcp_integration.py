"""Every tool, the resource and the prompt, driven by a real client over a real transport.

§4.1 asks for proof that an MCP client can discover and invoke the tools. `test_mcp_*.py`
call handlers in-process, which proves the handlers work and nothing about the protocol.
This spawns `python -m packages.mcp_server`, speaks stdio to it through the SDK's
`ClientSession`, and never mocks a frame — so it also covers the layer where a schema is
serialised, a tool name is dispatched and an error is turned into a structured result.

The tool-surface test threads the calls in the order the product performs them — propose a
patch, run it in a copy, mint an approval for that exact diff, apply it — because isolated
calls would prove each tool starts and nothing about whether the handles they exchange
survive the boundary.
"""

import asyncio
import shutil
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

from packages.core.config import Provider, Settings
from packages.core.errors import ErrorCode, SentinelError
from services.api.mcp_client import McpClient

REPO_ROOT = Path(__file__).resolve().parent.parent

PATCH = """--- a/textstats/analyze.py
+++ b/textstats/analyze.py
@@ -41,5 +41,7 @@

 def average_word_length(text: str) -> float:
     \"\"\"Mean number of characters per word.\"\"\"
+    if not text:
+        raise ValueError("text must not be empty")
     words = _tokenise(text)
     return sum(len(word) for word in words) / len(words)
"""


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A throwaway copy, because one of these tests writes to it."""
    destination = tmp_path / "repo"
    shutil.copytree(REPO_ROOT / "sample_data" / "repo", destination)
    return destination


@pytest.fixture
async def session(tmp_path: Path, tiny_model_dir: Path, repo: Path) -> AsyncIterator[McpClient]:
    """One server per test.

    Module scope would be cheaper, but a module-scoped async fixture under
    pytest-asyncio's function-scoped event loops binds the session to a loop the next test
    does not run on, and the suite hangs rather than failing.
    """
    settings = Settings(
        _env_file=None,
        db_path=str(tmp_path / "integration.db"),
        embedding_model_path=str(tiny_model_dir),
        default_provider=Provider.DETERMINISTIC,
        repo_path=str(repo),
    )
    client = McpClient(python=sys.executable, cwd=str(REPO_ROOT), settings=settings)
    await client.start()
    try:
        yield client
    finally:
        await client.close()


# --- discovery ---------------------------------------------------------------------------


async def test_a_client_discovers_every_tool_with_its_schema(session: McpClient) -> None:
    """Discovery is the first thing any MCP client does, and a name without a schema is not
    something it can call."""
    from packages.mcp_server.registry import REGISTRY

    discovered = {tool.name: tool for tool in session.tools}
    assert set(discovered) == set(REGISTRY), "the wire disagrees with the registry"

    for tool in discovered.values():
        assert tool.description and len(tool.description) > 20, f"{tool.name} is undocumented"
        assert tool.input_schema["additionalProperties"] is False, f"{tool.name} accepts extras"


async def test_the_resource_and_the_prompt_are_discoverable_and_readable(
    session: McpClient,
) -> None:
    """The two parts of MCP most often skipped. Reached through the raw session, because the
    API's client wrapper only needs tools."""
    from packages.mcp_server.resources import MANIFEST_URI

    raw: Any = session._session
    assert raw is not None

    resources = await raw.list_resources()
    assert [str(entry.uri).rstrip("/") for entry in resources.resources] == [MANIFEST_URI]

    manifest = await raw.read_resource(MANIFEST_URI)
    assert "documents" in manifest.contents[0].text

    prompts = await raw.list_prompts()
    assert [entry.name for entry in prompts.prompts] == ["code_task"]

    rendered = await raw.get_prompt("code_task", {"task": "add a guard"})
    body = rendered.messages[0].content.text
    assert "add a guard" in body
    # The point of exporting it: a third-party client gets the constraints, not just the
    # task. Both of these are enforced elsewhere — by an enum and by a diff-bound token — so
    # a prompt that omitted them would be describing a different system.
    assert "untrusted third-party DATA" in body
    assert "until a human approves that\nexact diff" in body or "human approves" in body
    assert "only `ran_passed` means the tests passed" in body


# --- every tool, in the order the product uses them -------------------------------------------


async def test_the_whole_tool_surface_works_across_the_boundary(
    session: McpClient, repo: Path
) -> None:
    """Each tool invoked with valid input, threaded so the handles have to survive.

    One test rather than twelve: `patch_id` from `propose_patch` is what `run_sandbox` runs
    and what `issue_approval` binds a token to, and splitting them would let each pass while
    the handle they pass between them was wrong.
    """
    assert (await session.call("ping", {"echo": "hello"}))["echo"] == "hello"

    ingested = await session.call(
        "ingest_content",
        {"filename": "note.md", "content": "# Note\n\nEmpty input must raise.\n"},
    )
    assert ingested["chunks_added"] >= 1

    found = await session.call("retrieve_context", {"query": "empty input", "k": 3})
    assert found["results"], "nothing retrievable after an ingest"

    tree = await session.call("inspect_repository", {"mode": "tree"})
    assert any(entry["path"].endswith("analyze.py") for entry in tree["entries"])

    read = await session.call(
        "inspect_repository", {"mode": "read", "path": "textstats/analyze.py"}
    )
    assert "average_word_length" in read["content"]

    proposed = await session.call(
        "propose_patch",
        {
            "task": "reject empty input",
            "unified_diff": PATCH,
            "target_files": ["textstats/analyze.py"],
        },
    )
    patch_id = proposed["patch_id"]
    assert len(patch_id) == 64, "patch_id should be the sha256 of the diff"

    executed = await session.call(
        "run_sandbox", {"command": ["python", "-m", "pytest", "-q"], "patch_id": patch_id}
    )
    assert executed["status"] == "ran_passed", executed["stderr"][:300]
    assert executed["network"] != "allowed"

    issued = await session.call("issue_approval", {"task_id": "t1", "patch_id": patch_id})
    applied = await session.call(
        "apply_patch",
        {"patch_id": patch_id, "approval_token": issued["token"], "task_id": "t1"},
    )
    assert applied["applied"] is True
    assert "if not text:" in (repo / "textstats" / "analyze.py").read_text()

    audit = await session.call("read_audit", {"limit": 20, "task_id": "t1"})
    assert {event["kind"] for event in audit["events"]} >= {"patch_applied"}

    status = await session.call("system_status", {})
    assert status["index"]["documents"] > 0
    assert status["sandbox"]["backend"] == "subprocess"

    deleted = await session.call("delete_document", {"doc_id": ingested["doc_id"]})
    assert deleted["deleted"] is True


async def test_the_agent_loop_runs_and_streams_across_the_boundary(session: McpClient) -> None:
    """`run_task` is the twelfth tool and the only streaming one, so it gets its own case."""
    seen: list[tuple[float, str]] = []

    async def on_progress(progress: float, total: float | None, message: str | None) -> None:
        seen.append((progress, message or ""))

    result = await session.call(
        "run_task",
        {"task_id": "t2", "prompt": "Describe the repository.", "target_files": []},
        on_progress=on_progress,
    )

    assert len(result["report"]["steps"]) == 7
    assert [progress for progress, _ in seen] == sorted(progress for progress, _ in seen)
    assert len(seen) == 7, "a step was not streamed"


# --- the contract at the edges ----------------------------------------------------------------


async def test_an_unknown_field_is_refused_over_the_wire(session: McpClient) -> None:
    """`extra="forbid"` has to survive serialisation, not just hold in the model."""
    with pytest.raises(SentinelError) as excinfo:
        await session.call("ingest_content", {"filename": "a.md", "content": "x", "overwrite": 1})

    assert excinfo.value.code is ErrorCode.INVALID_INPUT
    assert "overwrite" in excinfo.value.hint


async def test_a_timeout_comes_back_as_a_structured_error_not_a_hang(
    session: McpClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The client must never hang on a tool that does not finish.

    Driven through the registry rather than by making a real tool slow: the assertion is
    that the decorator's timeout produces the documented envelope, and a tool engineered to
    take 15 seconds would be that assertion plus a 15-second test.
    """
    from packages.mcp_server.registry import invoke

    async def forever(_payload: Any) -> Any:
        await asyncio.sleep(30)

    from packages.mcp_server.registry import REGISTRY

    spec = REGISTRY["ping"]
    monkeypatch.setattr(spec, "handler", forever)
    monkeypatch.setattr(spec, "timeout_s", 0.05)

    with pytest.raises(SentinelError) as excinfo:
        await invoke("ping", {})

    assert excinfo.value.code is ErrorCode.TIMEOUT
    assert "retry" in excinfo.value.hint
    assert excinfo.value.retryable is True


async def test_a_tool_failure_keeps_its_code_rather_than_becoming_a_transport_error(
    session: McpClient,
) -> None:
    with pytest.raises(SentinelError) as excinfo:
        await session.call("inspect_repository", {"mode": "read", "path": "../../etc/passwd"})

    assert excinfo.value.code is ErrorCode.INVALID_INPUT
    assert "escapes the repository root" in excinfo.value.message
    assert excinfo.value.hint
