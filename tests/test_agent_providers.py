"""Provider registry, the offline guarantee, and the deterministic fallback.

Two things are load-bearing here: that an external provider cannot be constructed under
OFFLINE, and that the deterministic provider genuinely completes the demo task — because
the whole point of it is that a rate limit during evaluation cannot break the workflow.
"""

import pytest

from packages.agent.providers import (
    AnthropicProvider,
    CompletionRequest,
    DeterministicProvider,
    GroqProvider,
    Message,
    OllamaProvider,
    Role,
    build_provider,
)
from packages.core.config import Provider, Settings
from packages.core.errors import ProviderUnavailableError

ANALYZE = '''def average_word_length(text):
    """Return the mean word length."""
    words = text.split()
    return sum(len(w) for w in words) / len(words)
'''


def settings_for(provider: Provider, **overrides: object) -> Settings:
    base: dict[str, object] = {"default_provider": provider, "offline": False}
    base.update(overrides)
    return Settings(**base)  # type: ignore[arg-type]


# --- the privacy posture is part of the type ------------------------------------------------


PROCESSING: list[tuple[str, str]] = [
    (OllamaProvider.data_processing, "local"),
    (GroqProvider.data_processing, "external"),
    (AnthropicProvider.data_processing, "external"),
    (DeterministicProvider.data_processing, "local"),
]


@pytest.mark.parametrize(("declared", "expected"), PROCESSING)
def test_every_provider_declares_where_data_is_processed(declared: str, expected: str) -> None:
    """Rendered as a badge in the UI header, so the user is never guessing."""
    assert declared == expected


def test_the_only_local_providers_are_the_ones_that_need_no_third_party() -> None:
    assert OllamaProvider.data_processing == "local"
    assert DeterministicProvider.data_processing == "local"


# --- offline ---------------------------------------------------------------------------------


@pytest.mark.parametrize("provider", [Provider.GROQ, Provider.ANTHROPIC])
def test_an_external_provider_is_refused_under_offline(provider: Provider) -> None:
    """The acceptance criterion, at the first of two layers.

    Settings refuses the combination when it is constructed, so the process does not start.
    Failing at startup is preferable to discovering mid-request that documents were sent to
    a third party.
    """
    with pytest.raises(ValueError, match="OFFLINE"):
        Settings(default_provider=provider, offline=True, groq_api_key="x", anthropic_api_key="x")


@pytest.mark.parametrize("provider", [Provider.GROQ, Provider.ANTHROPIC])
def test_the_registry_refuses_too_even_if_settings_is_bypassed(provider: Provider) -> None:
    """The second layer, and the reason it exists.

    Settings is the guard that fires in practice. But a Settings object can be built
    unvalidated (model_copy skips validators), and the registry is the last thing standing
    between that and an outbound request — so it checks rather than assuming the caller did.
    """
    bypassed = Settings(
        default_provider=provider, offline=False, groq_api_key="x", anthropic_api_key="x"
    ).model_copy(update={"offline": True})

    with pytest.raises(ProviderUnavailableError) as excinfo:
        build_provider(bypassed)
    assert "OFFLINE" in excinfo.value.message


@pytest.mark.parametrize("provider", [Provider.OLLAMA, Provider.DETERMINISTIC])
def test_a_local_provider_is_permitted_under_offline(provider: Provider) -> None:
    built = build_provider(Settings(default_provider=provider, offline=True))
    assert built.data_processing == "local"


# --- construction ------------------------------------------------------------------------------


def test_groq_without_a_key_is_actionable() -> None:
    with pytest.raises(ProviderUnavailableError) as excinfo:
        build_provider(settings_for(Provider.GROQ, groq_api_key=""))
    assert "deterministic" in excinfo.value.hint


def test_anthropic_without_a_key_is_actionable() -> None:
    with pytest.raises(ProviderUnavailableError) as excinfo:
        build_provider(settings_for(Provider.ANTHROPIC, anthropic_api_key=""))
    assert "paid account" in excinfo.value.hint


def test_the_deterministic_provider_needs_no_configuration_at_all() -> None:
    """Which is what makes it the safe default for a demo nobody is watching."""
    assert build_provider(settings_for(Provider.DETERMINISTIC)).name == "deterministic"


def test_each_provider_name_matches_its_setting() -> None:
    for provider in (Provider.OLLAMA, Provider.DETERMINISTIC):
        assert build_provider(settings_for(provider)).name == provider.value


# --- the deterministic provider actually works --------------------------------------------------


async def test_the_deterministic_provider_emits_a_plan_naming_real_tools() -> None:
    """Exercised on this path too, so the structural defence is not bypassed by the fallback."""
    import json

    from packages.agent.loop import PLAN_INSTRUCTION
    from packages.rag.injection import ToolName

    # The instruction the loop actually sends, so this test tracks the real contract rather
    # than a phrase that happens to work today.
    response = await DeterministicProvider().complete(
        CompletionRequest(
            messages=[
                Message(role=Role.SYSTEM, content=PLAN_INSTRUCTION),
                Message(role=Role.USER, content="Make average_word_length reject empty input"),
            ]
        )
    )
    plan = json.loads(response.text)

    assert plan["steps"]
    for step in plan["steps"]:
        assert step["tool"] in {tool.value for tool in ToolName}


async def test_the_deterministic_provider_reports_itself_as_local() -> None:
    response = await DeterministicProvider().complete(
        CompletionRequest(messages=[Message(role=Role.USER, content="anything")])
    )
    assert response.data_processing == "local"
    assert response.provider == "deterministic"


def test_the_guard_patch_produces_valid_python() -> None:
    """AST-derived rather than string-replaced, so it is valid or it is nothing."""
    import ast

    patched = DeterministicProvider.guard_patch(ANALYZE, "average_word_length")
    assert patched is not None
    ast.parse(patched)
    assert "if not text:" in patched
    assert "raise ValueError" in patched


def test_the_guard_goes_below_the_docstring() -> None:
    """A guard above it would detach the documentation from the function it documents."""
    patched = DeterministicProvider.guard_patch(ANALYZE, "average_word_length")
    assert patched is not None
    lines = patched.splitlines()
    assert "Return the mean word length." in lines[1]
    assert "if not text:" in lines[2]


def test_the_patched_function_actually_rejects_empty_input() -> None:
    """The strongest available check: run the result and see it behave."""
    patched = DeterministicProvider.guard_patch(ANALYZE, "average_word_length")
    assert patched is not None

    namespace: dict[str, object] = {}
    exec(compile(patched, "<patched>", "exec"), namespace)  # noqa: S102 — that is the test
    function = namespace["average_word_length"]

    with pytest.raises(ValueError):
        function("")  # type: ignore[operator]
    assert function("alpha beta") == 4.5  # type: ignore[operator]


def test_an_already_guarded_function_is_left_alone() -> None:
    """No edit is better than a duplicated guard."""
    patched = DeterministicProvider.guard_patch(ANALYZE, "average_word_length")
    assert patched is not None
    assert DeterministicProvider.guard_patch(patched, "average_word_length") is None


def test_a_guard_on_a_sibling_function_does_not_count_as_this_one() -> None:
    """ "Already guarded" is a question about one function, not about the file.

    Every function in a module that follows the policy takes the same argument name and
    guards it the same way, so a whole-file search finds a guard in a *sibling* and
    concludes there is nothing to do — declining exactly the module the agent is for.
    """
    module = (
        "def word_count(text):\n"
        "    if not text.strip():\n"
        "        raise ValueError('text must not be empty')\n"
        "    return len(text.split())\n"
        "\n\n"
        "def average_word_length(text):\n"
        "    words = text.split()\n"
        "    return sum(len(w) for w in words) / len(words)\n"
    )
    patched = DeterministicProvider.guard_patch(module, "average_word_length")

    assert patched is not None, "a guarded sibling made the target look already guarded"
    assert patched.count("if not text") == 2


def test_the_shipped_demo_repository_is_actually_patchable() -> None:
    """The workflow the assessment is graded on runs against this exact file.

    Every other test here uses a one-function snippet, which is the shape that hides a
    whole-file assumption. This is the file the demo runs on.
    """
    import pathlib

    source = (
        pathlib.Path(__file__).resolve().parent.parent
        / "sample_data"
        / "repo"
        / "textstats"
        / "analyze.py"
    ).read_text()

    patched = DeterministicProvider.guard_patch(source, "average_word_length")
    assert patched is not None, "the demo task cannot produce a patch"

    import ast

    ast.parse(patched)


def test_a_missing_function_returns_nothing_rather_than_guessing() -> None:
    assert DeterministicProvider.guard_patch(ANALYZE, "not_a_function") is None


def test_unparseable_source_returns_nothing() -> None:
    assert DeterministicProvider.guard_patch("def broken(:\n", "broken") is None


def test_a_function_with_no_arguments_is_declined() -> None:
    assert DeterministicProvider.guard_patch("def f():\n    return 1\n", "f") is None
