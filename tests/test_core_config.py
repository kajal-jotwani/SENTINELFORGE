import pytest
from pydantic import Field, ValidationError

from packages.core.config import CHILD_ENVIRONMENT_EXCLUDED, Provider, Settings

# Deliberately not shaped like a real Groq key: tests/test_repo_structure.py scans tracked
# files for credential patterns, and a realistic-looking fixture trips it.
FAKE_KEY = "redaction-probe-value"


def _settings(**overrides: object) -> Settings:
    """Build settings from explicit values, ignoring any .env on the developer's machine."""
    defaults: dict[str, object] = {"_env_file": None}
    defaults.update(overrides)
    return Settings(**defaults)  # type: ignore[arg-type]


def test_defaults_are_offline_and_local() -> None:
    settings = _settings()
    assert settings.offline is True
    assert settings.default_provider is Provider.OLLAMA
    assert settings.data_processing == "local"


def test_offline_rejects_external_provider() -> None:
    with pytest.raises(ValidationError, match="OFFLINE=1 forbids"):
        _settings(offline=True, default_provider=Provider.GROQ)


def test_external_provider_allowed_when_not_offline() -> None:
    settings = _settings(offline=False, default_provider=Provider.GROQ)
    assert settings.data_processing == "external"


def test_deterministic_provider_counts_as_local() -> None:
    assert _settings(default_provider=Provider.DETERMINISTIC).data_processing == "local"


def test_cpu_budget_above_wall_clock_is_rejected() -> None:
    with pytest.raises(ValidationError, match="SANDBOX_CPU_SECONDS"):
        _settings(sandbox_cpu_seconds=60, sandbox_wall_timeout_s=30)


def test_api_keys_are_not_exposed_by_repr() -> None:
    settings = _settings(
        offline=False,
        default_provider=Provider.GROQ,
        groq_api_key=FAKE_KEY,
    )
    assert FAKE_KEY not in repr(settings)
    assert FAKE_KEY not in str(settings.model_dump())
    assert settings.groq_api_key.get_secret_value() == FAKE_KEY


def test_cors_origins_parsed_from_comma_list() -> None:
    settings = _settings(cors_allow_origins="http://a.test, http://b.test ,")
    assert settings.cors_origins == ["http://a.test", "http://b.test"]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("sandbox_memory_mb", 0),
        ("sandbox_max_processes", -1),
        ("max_upload_bytes", 0),
        ("retrieval_top_k", 21),
    ],
)
def test_out_of_range_limits_are_rejected(field: str, value: int) -> None:
    with pytest.raises(ValidationError):
        _settings(**{field: value})


# --- the environment handed to the spawned MCP server ----------------------------------------


def test_every_setting_survives_the_round_trip_to_the_child(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The child re-parses these, so a value that stringifies badly reverts it to a default.

    Rebuilt from the real environment rather than from keyword arguments, because that is
    the only path where `case_sensitive=False` applies — the uppercase names are matched by
    the env source, and passing them as kwargs would silently exercise nothing.

    Asserted field by field rather than spot-checked: bools, ints and the provider enum each
    take a different route through `str()`, and a divergence means the process doing the
    work is configured differently from the one that reported the configuration.
    """
    parent = _settings(
        offline=False,
        default_provider=Provider.GROQ,
        groq_api_key=FAKE_KEY,
        sandbox_allow_network=True,
        rrf_k=17,
        db_path="/tmp/round-trip.db",  # noqa: S108
    )
    for name, value in parent.child_environment().items():
        monkeypatch.setenv(name, value)
    child = Settings(_env_file=None)

    for name in Settings.model_fields:
        if name in CHILD_ENVIRONMENT_EXCLUDED:
            continue
        assert getattr(child, name) == getattr(parent, name), f"{name} did not survive"


def test_a_field_that_cannot_round_trip_fails_loudly() -> None:
    """ "Derived from the fields" is only safe if an unrepresentable field is an error."""

    class WithAList(Settings):
        extra_origins: list[str] = Field(default_factory=lambda: ["a", "b"])

    with pytest.raises(TypeError, match="round-trip"):
        WithAList(_env_file=None).child_environment()


def test_the_api_credential_is_not_handed_to_the_child() -> None:
    """Nothing behind the boundary authenticates HTTP requests, and the sandbox runs as a
    child of that process — so an unused secret in its environment is pure exposure."""
    environment = _settings(api_token=FAKE_KEY).child_environment()

    assert "API_TOKEN" not in environment
    assert FAKE_KEY not in environment.values()


def test_the_provider_key_does_cross_because_the_child_calls_the_provider() -> None:
    environment = _settings(
        offline=False, default_provider=Provider.GROQ, groq_api_key=FAKE_KEY
    ).child_environment()
    assert environment["GROQ_API_KEY"] == FAKE_KEY


def test_env_example_covers_every_setting() -> None:
    """A setting absent from .env.example is undiscoverable to whoever deploys this."""
    from pathlib import Path

    text = Path(__file__).resolve().parent.parent.joinpath(".env.example").read_text()
    documented = {
        line.split("=", 1)[0].strip().lower()
        for line in text.splitlines()
        if "=" in line and not line.strip().startswith("#")
    }
    missing = set(Settings.model_fields) - documented
    assert not missing, f"undocumented settings: {sorted(missing)}"
