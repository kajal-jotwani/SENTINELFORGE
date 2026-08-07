"""The deployment files, checked against the code they deploy.

These do not build an image — that needs a registry and a daemon, and CI is where it should
happen. What they can catch is the class of failure that survives a green build and shows up
as a broken demo: an env var that no longer exists, a health path that is not a route, a
model directory the runtime does not look in, a dependency the sandbox needs at runtime that
was declared as dev-only.

Every one of those has a symptom that looks like something else. `EMBEDDING_MODEL_PATH`
pointing at the wrong directory is a service that starts, passes its health check, and
answers every question with PROVIDER_UNAVAILABLE.
"""

import re
import tomllib
from pathlib import Path

import pytest
import yaml

from packages.core.config import Settings
from services.api.main import create_app

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCKERFILE = (REPO_ROOT / "Dockerfile").read_text()
COMPOSE = yaml.safe_load((REPO_ROOT / "compose.yaml").read_text())
RENDER = yaml.safe_load((REPO_ROOT / "render.yaml").read_text())
PYPROJECT = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())

RENDER_SERVICE = RENDER["services"][0]


def env_of(source: dict[str, str]) -> set[str]:
    return {key.lower() for key in source}


# --- the settings these files claim to set ---------------------------------------------------


# Toolchain variables, not application settings. Listed rather than pattern-matched so
# adding one is a deliberate edit here instead of a name that quietly stops being checked.
INFRASTRUCTURE = {
    "path",
    "pythonunbuffered",
    "pythondontwritebytecode",
    "uv_compile_bytecode",
    "uv_link_mode",
    "uv_project_environment",
}


def _dockerfile_env() -> set[str]:
    """Names assigned by `ENV`, including the multi-line continued form."""
    names = set()
    for statement in re.findall(r"^ENV\s+(.+?)(?=\n(?![ \t])|\Z)", DOCKERFILE, re.M | re.S):
        names.update(re.findall(r"([A-Z_][A-Z0-9_]*)=", statement))
    return {name.lower() for name in names} - INFRASTRUCTURE


@pytest.mark.parametrize(
    ("label", "names"),
    [
        ("Dockerfile", _dockerfile_env()),
        ("compose.yaml", env_of(COMPOSE["services"]["api"]["environment"])),
        ("render.yaml", {var["key"].lower() for var in RENDER_SERVICE["envVars"]}),
    ],
)
def test_every_configured_variable_is_a_real_setting(label: str, names: set[str]) -> None:
    """A variable nothing reads is a decision that silently did not take effect."""
    unknown = names - set(Settings.model_fields)
    assert not unknown, f"{label} sets variables no setting reads: {sorted(unknown)}"


def test_the_deployment_defaults_actually_validate() -> None:
    """Settings has cross-field rules — OFFLINE forbids an external provider, and the CPU
    budget must fit inside the wall clock. A blueprint that violates one deploys a service
    that refuses to start."""
    values = {
        var["key"].lower(): var["value"] for var in RENDER_SERVICE["envVars"] if "value" in var
    }
    Settings(_env_file=None, **values)


def test_the_demo_needs_no_credential() -> None:
    """A required key is an automatic disqualifier, and an evaluator who has to sign up for
    anything has already met one."""
    keys = {var["key"] for var in RENDER_SERVICE["envVars"]}
    assert "API_TOKEN" not in keys
    assert not {"GROQ_API_KEY", "ANTHROPIC_API_KEY"} & keys

    provider = next(
        var["value"] for var in RENDER_SERVICE["envVars"] if var["key"] == "DEFAULT_PROVIDER"
    )
    assert provider == "deterministic", "the deployed default must need no third party"


# --- the image and the code agree ------------------------------------------------------------


def test_the_baked_model_is_where_the_runtime_looks_for_it() -> None:
    """OFFLINE=1 refuses to fetch weights, so a path mismatch is a service that starts
    healthy and then cannot answer a single question."""
    baked = re.search(r"save_pretrained\('([^']+)'\)", DOCKERFILE)
    configured = re.search(r"EMBEDDING_MODEL_PATH=(\S+)", DOCKERFILE)

    assert baked and configured, "the Dockerfile no longer bakes a model"
    assert baked.group(1) == configured.group(1)
    assert "OFFLINE=1" in DOCKERFILE or 'OFFLINE: "1"' in DOCKERFILE


def test_the_health_check_targets_a_route_that_exists() -> None:
    paths = create_app().openapi()["paths"]
    assert RENDER_SERVICE["healthCheckPath"] in paths

    probed = re.search(r"CMD curl -fsS http://127\.0\.0\.1:\d+(/\S*)", DOCKERFILE)
    assert probed and probed.group(1) in paths


def test_the_health_check_reads_the_field_not_the_status_code() -> None:
    """`degraded` is a 200. A check that only asked for 2xx would pass while the MCP child
    is down, which is the one thing /api/health exists to catch."""
    assert '"status":"ok"' in DOCKERFILE


def test_the_runtime_image_has_every_command_the_sandbox_allows() -> None:
    """A command on the allowlist that the image does not have is exit 127, reported as a
    failing test run — the least informative result the sandbox can produce."""
    from packages.sandbox.policy import ALLOWED_COMMANDS

    # The base image and coreutils, then whatever apt and the runtime dependencies add.
    # Package names are not binary names, so the two that differ are mapped rather than
    # assumed — `nodejs` is what provides `node`.
    provides = {"nodejs": "node"}
    installed = {"python", "python3", "ls", "cat"}
    packages = re.findall(r"apt-get install[^\n]*?-y ([^\n\\]+)", DOCKERFILE)
    assert packages, "the apt-get line moved; this test is no longer reading it"
    installed |= {provides.get(name, name) for name in packages[0].split()}
    installed |= {name.split(">")[0].split("[")[0] for name in PYPROJECT["project"]["dependencies"]}

    missing = ALLOWED_COMMANDS - installed
    assert not missing, f"allowlisted commands the image does not install: {sorted(missing)}"


def test_the_test_runner_is_a_runtime_dependency() -> None:
    """The sandbox runs pytest against the repository under review. Declared as dev-only, an
    image built with `--no-dev` reports every task as ran_failed."""
    runtime = {name.split(">")[0].split("[")[0] for name in PYPROJECT["project"]["dependencies"]}
    assert "pytest" in runtime
    assert "--no-dev" in DOCKERFILE, "the image should not ship ruff and mypy"


def test_the_image_runs_unprivileged() -> None:
    """Not hygiene: RLIMIT_NPROC does not apply to root, so a sandbox running as root has no
    fork-bomb control at all."""
    assert re.search(r"^USER\s+\w+", DOCKERFILE, re.M)
    assert DOCKERFILE.index("USER ") < DOCKERFILE.index("CMD ")


def test_the_web_bundle_is_built_and_copied_in() -> None:
    """`static/` is gitignored, so the image is the only place it comes from."""
    assert "npm ci" in DOCKERFILE and "npm run build" in DOCKERFILE
    assert "COPY --from=web" in DOCKERFILE
    assert "test -f /build/static/index.html" in DOCKERFILE, "a silent empty build is worse"


def test_the_node_toolchain_does_not_reach_the_runtime_image() -> None:
    """300 MB of build tooling on an instance with 512 MB of RAM."""
    runtime = DOCKERFILE[DOCKERFILE.index("FROM python:") :]
    assert "npm" not in runtime


def test_nothing_is_deployed_with_a_secret_baked_in() -> None:
    for path in ("Dockerfile", "compose.yaml", "render.yaml"):
        text = (REPO_ROOT / path).read_text()
        for pattern in (r"sk-ant-[A-Za-z0-9_-]{8,}", r"gsk_[A-Za-z0-9]{20,}"):
            assert not re.search(pattern, text), f"{path} contains a credential"


# --- compose -----------------------------------------------------------------------------------


def test_ollama_is_reachable_from_the_api_and_from_nowhere_else() -> None:
    """ "Local" has to mean something. A published port would put the model server on the
    host's network for anything else to talk to."""
    ollama = COMPOSE["services"]["ollama"]
    assert "ports" not in ollama, "the model server must not be published to the host"
    assert ollama["expose"] == ["11434"]


def test_compose_runs_offline_against_the_sidecar() -> None:
    environment = COMPOSE["services"]["api"]["environment"]
    assert environment["OFFLINE"] == "1"
    assert environment["OLLAMA_BASE_URL"] == "http://ollama:11434"
    # And that URL has to survive the validator that keeps Ollama local.
    Settings(_env_file=None, ollama_base_url=environment["OLLAMA_BASE_URL"])
