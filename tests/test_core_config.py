import pytest
from pydantic import ValidationError

from packages.core.config import Provider, Settings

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
