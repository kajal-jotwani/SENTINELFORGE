"""The only module that reads the environment.

Enforced by tests/test_core_boundaries.py: no other module may touch os.environ or
os.getenv. Keeping environment access in one place is what makes "no hardcoded secrets"
checkable rather than aspirational.
"""

from enum import StrEnum
from functools import lru_cache
from typing import Literal, Self

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0", "ollama"})  # noqa: S104


class Provider(StrEnum):
    OLLAMA = "ollama"
    GROQ = "groq"
    ANTHROPIC = "anthropic"
    DETERMINISTIC = "deterministic"


EXTERNAL_PROVIDERS = frozenset({Provider.GROQ, Provider.ANTHROPIC})

# Settings the MCP server has no use for. Everything else crosses to the child.
CHILD_ENVIRONMENT_EXCLUDED = frozenset({"api_token", "api_host", "api_port", "cors_allow_origins"})


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_env: str = "local"
    log_level: str = "INFO"
    api_host: str = "0.0.0.0"  # noqa: S104 — container binding; exposure is the host's concern
    api_port: int = 8000

    cors_allow_origins: str = "http://localhost:5173"
    api_token: SecretStr = SecretStr("")
    max_upload_bytes: int = Field(default=10_485_760, gt=0)
    rate_limit_per_minute: int = Field(default=60, gt=0)
    rate_limit_expensive_per_minute: int = Field(default=10, gt=0)

    default_provider: Provider = Provider.OLLAMA
    offline: bool = True

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5-coder:1.5b"
    groq_api_key: SecretStr = SecretStr("")
    groq_model: str = "llama-3.3-70b-versatile"
    anthropic_api_key: SecretStr = SecretStr("")
    anthropic_model: str = "claude-sonnet-5"

    embedding_backend: Literal["model2vec", "ollama"] = "model2vec"
    embedding_model: str = "minishlab/potion-base-8M"
    embedding_model_path: str = ""
    ollama_embedding_model: str = "nomic-embed-text"
    retrieval_top_k: int = Field(default=6, gt=0, le=20)
    rrf_k: int = Field(default=60, gt=0)

    db_path: str = "/tmp/sentinelforge.db"  # noqa: S108 — free tier has no persistent disk
    repo_path: str = "sample_data/repo"

    # No `sandbox_backend`. One existed, defaulting to "auto", and nothing read it — a
    # setting that appeared to offer a choice the code could not make. `system_status`
    # reports the backend from the live object, which cannot disagree with what is running.
    sandbox_wall_timeout_s: int = Field(default=30, gt=0)
    sandbox_cpu_seconds: int = Field(default=20, gt=0)
    sandbox_memory_mb: int = Field(default=192, gt=0)
    sandbox_max_processes: int = Field(default=64, gt=0)
    sandbox_max_file_size_mb: int = Field(default=8, gt=0)
    sandbox_max_open_files: int = Field(default=64, gt=0)
    sandbox_max_output_bytes: int = Field(default=262_144, gt=0)
    sandbox_max_concurrent: int = Field(default=1, gt=0)
    sandbox_allow_network: bool = False
    # RLIMIT_NPROC does not apply to root, so a sandbox running as root has no fork-bomb
    # control. 65534 is nobody/nogroup. Ignored when the server is already unprivileged.
    sandbox_uid: int = 65534
    sandbox_gid: int = 65534

    approval_ttl_seconds: int = Field(default=600, gt=0)

    @field_validator("ollama_base_url")
    @classmethod
    def _ollama_must_be_local(cls, value: str) -> str:
        """Ollama is described as a local provider; this is what makes that true.

        Without it, the embedding and completion paths both send document text wherever
        this URL points, and the "no data leaves the machine" claim is one env var from
        being false. `ollama` is allowed because compose.yaml addresses the sidecar by
        service name on a private network.
        """
        from urllib.parse import urlparse

        host = urlparse(value).hostname
        if host not in LOOPBACK_HOSTS:
            raise ValueError(
                f"OLLAMA_BASE_URL must point at a loopback host, got {host!r}; "
                "Ollama is a local provider and routing it off-box would send document "
                "text to a third party"
            )
        return value

    def child_environment(self) -> dict[str, str]:
        """This configuration as environment variables, for the spawned MCP server.

        The SDK hands a spawned child a filtered environment — HOME, PATH, SHELL, TERM —
        which is the right default for someone else's server and the wrong one for ours:
        the child is where retrieval, execution and provider calls happen, so a deployment
        that sets DB_PATH or GROQ_API_KEY would find the process that needs them running on
        defaults.

        `API_TOKEN` is withheld because nothing behind the boundary authenticates HTTP
        requests. It would otherwise sit in the child's `/proc/<pid>/environ` for no reason,
        and the sandbox runs as a child of that process.

        The provider keys do have to cross, and the honest description of what protects them
        is narrower than "the sandbox's environment allowlist". That allowlist keeps them out
        of the sandboxed child's *own* environment; it does nothing about `/proc/<ppid>`,
        because the sandbox runs at the same uid as this process unless the backend was
        given `drop_privileges_to`. What actually closes that path is the command policy
        (§8.3 row 8): no allowlisted command may name a path outside the workspace, and
        `python -c` needs approval. What remains is a patch under test reading `/proc` while
        its own tests run, which is a limitation of OS-level rather than namespace
        isolation and is stated as one.

        Fields are read rather than enumerated so one added later is not forgotten — and a
        field whose type does not survive the round trip raises here rather than silently
        reverting the child to a default.
        """
        environment: dict[str, str] = {}
        for name in type(self).model_fields:
            if name in CHILD_ENVIRONMENT_EXCLUDED:
                continue
            value = getattr(self, name)
            if isinstance(value, SecretStr):
                environment[name.upper()] = value.get_secret_value()
            elif isinstance(value, str | int | float | bool | StrEnum):
                environment[name.upper()] = str(value)
            else:
                raise TypeError(
                    f"{name} is a {type(value).__name__}, which does not round-trip through "
                    "an environment variable; give it a scalar type or exclude it explicitly"
                )
        return environment

    @property
    def cors_origins(self) -> list[str]:
        return [origin.strip() for origin in self.cors_allow_origins.split(",") if origin.strip()]

    @property
    def data_processing(self) -> Literal["local", "external"]:
        return "external" if self.default_provider in EXTERNAL_PROVIDERS else "local"

    @model_validator(mode="after")
    def _offline_forbids_external_provider(self) -> Self:
        """Refuse an external provider under OFFLINE at construction, not at call time.

        Failing at startup is preferable to discovering mid-request that documents were
        sent to a third party.
        """
        if self.offline and self.default_provider in EXTERNAL_PROVIDERS:
            raise ValueError(
                f"OFFLINE=1 forbids DEFAULT_PROVIDER={self.default_provider.value}; "
                "use ollama or deterministic, or set OFFLINE=0"
            )
        return self

    @model_validator(mode="after")
    def _cpu_budget_within_wall_clock(self) -> Self:
        """A CPU limit above the wall timeout can never fire, which hides the real control."""
        if self.sandbox_cpu_seconds > self.sandbox_wall_timeout_s:
            raise ValueError(
                "SANDBOX_CPU_SECONDS must not exceed SANDBOX_WALL_TIMEOUT_S, "
                "or the CPU rlimit is unreachable"
            )
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
