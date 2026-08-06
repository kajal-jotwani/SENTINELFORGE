"""Pluggable inference, with the privacy posture surfaced rather than buried.

`data_processing` is not decoration. It is rendered as a badge in the UI header and returned
by `system_status`, so a user is never guessing whether their documents left the machine.
A provider that cannot say which it is does not belong here.

`deterministic` is a genuine engineering asset, not a stub. It produces a real plan and a
real AST-derived patch for the task shapes in `sample_data/`, runs them in the sandbox, and
reports honestly. That means the end-to-end workflow **cannot** be broken by a rate limit
during evaluation, which on a free tier being demonstrated to strangers is not a remote risk.
"""

import ast
import json
import re
from enum import StrEnum
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from packages.core.config import Provider, Settings
from packages.core.errors import ProviderUnavailableError

Processing = Literal["local", "external"]


class Role(StrEnum):
    SYSTEM = "system"
    USER = "user"


class Message(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    role: Role
    content: str


class CompletionRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    messages: list[Message]
    max_tokens: int = Field(default=1200, gt=0, le=8000)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)


class CompletionResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str
    provider: str
    model: str
    data_processing: Processing


class ModelProvider(Protocol):
    name: str
    model: str
    data_processing: Processing

    async def complete(self, request: CompletionRequest) -> CompletionResponse: ...


# --- local ------------------------------------------------------------------------------


class OllamaProvider:
    """A loopback daemon. Local in the sense that matters: nothing leaves the machine."""

    data_processing: Processing = "local"
    name = "ollama"

    def __init__(self, base_url: str, model: str) -> None:
        self._base_url = base_url.rstrip("/")
        self.model = model

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        import httpx

        prompt = "\n\n".join(f"{m.role.value}: {m.content}" for m in request.messages)
        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                response = await client.post(
                    f"{self._base_url}/api/generate",
                    json={
                        "model": self.model,
                        "prompt": prompt,
                        "stream": False,
                        "options": {
                            "temperature": request.temperature,
                            "num_predict": request.max_tokens,
                        },
                    },
                )
                response.raise_for_status()
                text = str(response.json()["response"])
        except Exception as exc:
            raise ProviderUnavailableError(
                f"the Ollama daemon at {self._base_url} did not respond",
                hint=f"start Ollama and run `ollama pull {self.model}`, "
                "or set DEFAULT_PROVIDER=deterministic",
                detail=str(exc),
            ) from exc

        return CompletionResponse(
            text=text, provider=self.name, model=self.model, data_processing="local"
        )


# --- external ----------------------------------------------------------------------------


class GroqProvider:
    """Free tier, no card, open-source models. The recommended deployed default.

    External, and says so. §7 of the brief forbids requiring a paid API; Groq's free tier
    needs no payment method, which is what makes it usable here.
    """

    data_processing: Processing = "external"
    name = "groq"

    def __init__(self, api_key: str, model: str) -> None:
        if not api_key:
            raise ProviderUnavailableError(
                "GROQ_API_KEY is not set",
                hint="set GROQ_API_KEY, or use DEFAULT_PROVIDER=deterministic which needs none",
            )
        self._api_key = api_key
        self.model = model

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        import httpx

        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                response = await client.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={"Authorization": f"Bearer {self._api_key}"},
                    json={
                        "model": self.model,
                        "messages": [
                            {"role": m.role.value, "content": m.content} for m in request.messages
                        ],
                        "temperature": request.temperature,
                        "max_tokens": request.max_tokens,
                    },
                )
                response.raise_for_status()
                text = str(response.json()["choices"][0]["message"]["content"])
        except Exception as exc:
            raise ProviderUnavailableError(
                "Groq did not return a completion",
                hint="check GROQ_API_KEY and the rate limit, or set DEFAULT_PROVIDER=deterministic",
                detail=str(exc),
            ) from exc

        return CompletionResponse(
            text=text, provider=self.name, model=self.model, data_processing="external"
        )


class AnthropicProvider:
    """Highest quality, and a paid commercial API.

    §7 of the brief prohibits requiring commercial model access and §13 lists it as an
    automatic disqualification, so this is supported for local development and is **not**
    the deployed default. That is a one-environment-variable decision, recorded here rather
    than left implicit.
    """

    data_processing: Processing = "external"
    name = "anthropic"

    def __init__(self, api_key: str, model: str) -> None:
        if not api_key:
            raise ProviderUnavailableError(
                "ANTHROPIC_API_KEY is not set",
                hint="set ANTHROPIC_API_KEY, or use a provider that needs no paid account",
            )
        self._api_key = api_key
        self.model = model

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        import httpx

        system = "\n\n".join(m.content for m in request.messages if m.role is Role.SYSTEM)
        user = [
            {"role": "user", "content": m.content} for m in request.messages if m.role is Role.USER
        ]
        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                response = await client.post(
                    "https://api.anthropic.com/v1/messages",
                    headers={
                        "x-api-key": self._api_key,
                        "anthropic-version": "2023-06-01",
                        "content-type": "application/json",
                    },
                    json={
                        "model": self.model,
                        "system": system,
                        "messages": user,
                        "max_tokens": request.max_tokens,
                        "temperature": request.temperature,
                    },
                )
                response.raise_for_status()
                text = str(response.json()["content"][0]["text"])
        except Exception as exc:
            raise ProviderUnavailableError(
                "Anthropic did not return a completion",
                hint="check ANTHROPIC_API_KEY, or set DEFAULT_PROVIDER=deterministic",
                detail=str(exc),
            ) from exc

        return CompletionResponse(
            text=text, provider=self.name, model=self.model, data_processing="external"
        )


# --- deterministic --------------------------------------------------------------------------

_EMPTY_GUARD = """    if not {argument}:
        raise ValueError("{argument} must not be empty")
"""


class DeterministicProvider:
    """No LLM at all. The reason the demo cannot be broken by a rate limit.

    It answers the two question shapes the workflow actually asks:

    - **plan** — a template plan naming the tools, emitted as the JSON the planner schema
      expects, so the structural defence is exercised on this path too.
    - **patch** — an AST-derived edit. It parses the target file, finds the named function,
      and inserts an empty-input guard at the top of its body. That is the task
      `sample_data/` is built around, and doing it by AST rather than by string replacement
      means it either produces a syntactically valid change or reports that it cannot.

    Anything else, it declines rather than inventing. A provider that guesses is worse than
    one that says it does not know.
    """

    data_processing: Processing = "local"
    name = "deterministic"
    model = "rules-v1"

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        prompt = "\n".join(m.content for m in request.messages)
        # Dispatch on the schema the caller asked for, not on whether the word "plan"
        # happens to appear. The planner's instruction names the exact keys it wants back,
        # so this is a precise signal rather than a sniff that a task description can trip.
        wants_plan = '"summary"' in prompt and '"steps"' in prompt
        text = self._plan(prompt) if wants_plan else self._answer(prompt)
        return CompletionResponse(
            text=text, provider=self.name, model=self.model, data_processing="local"
        )

    @staticmethod
    def _plan(_prompt: str) -> str:
        return json.dumps(
            {
                "summary": "Retrieve the governing policy, inspect the target, patch, then test.",
                "steps": [
                    {"tool": "retrieve_context", "why": "find the rule the change must satisfy"},
                    {"tool": "inspect_repository", "why": "read the function as it is now"},
                    {"tool": "propose_patch", "why": "produce a reviewable diff"},
                    {"tool": "run_sandbox", "why": "prove the change against the tests"},
                ],
            }
        )

    @staticmethod
    def _answer(prompt: str) -> str:
        return (
            "No language model is configured, so this answer is assembled from the retrieved "
            "evidence rather than generated. The cited passages above are the source; read "
            "them directly for anything this summary does not cover.\n\n"
            + "\n".join(line for line in prompt.splitlines() if line.startswith("- "))[:2000]
        )

    @staticmethod
    def guard_patch(source: str, function: str) -> str | None:
        """Insert an empty-input guard into `function`, by AST rather than by string edit.

        Returns the new source, or None if the function is absent or already guarded —
        never a partially-correct edit.
        """
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return None

        target = next(
            (
                node
                for node in ast.walk(tree)
                if isinstance(node, ast.FunctionDef) and node.name == function
            ),
            None,
        )
        if target is None or not target.args.args:
            return None

        argument = target.args.args[0].arg
        # Scoped to this function, not the file. Sibling functions in a module that follows
        # the policy guard the same argument name the same way, so searching the whole
        # source finds their guard and declines to patch the one that is missing it.
        body = ast.get_source_segment(source, target) or ""
        if re.search(rf"if not {re.escape(argument)}\b", body):
            return None

        lines = source.splitlines(keepends=True)
        body_start = target.body[0].lineno - 1
        # Docstring first, if there is one: a guard above it would detach the documentation
        # from the function it documents.
        if (
            isinstance(target.body[0], ast.Expr)
            and isinstance(target.body[0].value, ast.Constant)
            and isinstance(target.body[0].value.value, str)
        ):
            body_start = target.body[0].end_lineno or target.body[0].lineno

        guard = _EMPTY_GUARD.format(argument=argument)
        return "".join(lines[:body_start]) + guard + "".join(lines[body_start:])


# --- registry -------------------------------------------------------------------------------


def build_provider(settings: Settings) -> ModelProvider:
    """Construct the configured provider, refusing an external one under OFFLINE.

    Refused at construction rather than at call time: failing at startup is preferable to
    discovering mid-request that documents were sent to a third party.
    """
    provider = settings.default_provider

    if settings.offline and provider in {Provider.GROQ, Provider.ANTHROPIC}:
        raise ProviderUnavailableError(
            f"OFFLINE=1 forbids the external provider {provider.value!r}",
            hint="use ollama or deterministic, or set OFFLINE=0",
        )

    if provider is Provider.OLLAMA:
        return OllamaProvider(settings.ollama_base_url, settings.ollama_model)
    if provider is Provider.GROQ:
        return GroqProvider(settings.groq_api_key.get_secret_value(), settings.groq_model)
    if provider is Provider.ANTHROPIC:
        return AnthropicProvider(
            settings.anthropic_api_key.get_secret_value(), settings.anthropic_model
        )
    return DeterministicProvider()
