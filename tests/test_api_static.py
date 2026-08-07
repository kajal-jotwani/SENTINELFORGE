"""Serving the built SPA from the same origin as the API.

One service, one origin: no CORS in production and no second deployment to keep alive. The
risk that buys is ordering — a static mount at `/` that shadowed `/api` would turn every
call into a 404 against an asset directory, and nothing else in the suite would notice.
"""

from collections.abc import Iterator
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from api_harness import FakeMcp
from packages.core.config import Settings
from services.api import main

REPO_ROOT = Path(__file__).resolve().parent.parent
INDEX = "<!doctype html><title>SentinelForge</title><div id=root></div>"


@pytest.fixture
def built(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """A stand-in for `npm run build` output, so this runs without node."""
    static = tmp_path / "static"
    (static / "assets").mkdir(parents=True)
    (static / "index.html").write_text(INDEX)
    (static / "assets" / "index-abc123.js").write_text("console.log('app')")
    monkeypatch.setattr(main, "STATIC_DIR", static)
    yield static


def client_for(static_present: bool) -> TestClient:
    app = main.create_app(Settings(_env_file=None))
    app.state.mcp = FakeMcp()
    app.state.tasks = {}
    assert static_present or not main.STATIC_DIR.is_dir()
    return TestClient(app, raise_server_exceptions=False)


def test_the_spa_is_served_at_the_root(built: Path) -> None:
    response = client_for(True).get("/")
    assert response.status_code == 200
    assert "SentinelForge" in response.text


def test_hashed_assets_are_served(built: Path) -> None:
    assert client_for(True).get("/assets/index-abc123.js").status_code == 200


def test_the_static_mount_does_not_shadow_the_api(built: Path) -> None:
    """The mount is at `/`, so every route above it depends on being registered first."""
    client = client_for(True)
    assert client.get("/api/health").json()["status"] == "ok"
    assert client.get("/api/documents").status_code == 200
    assert client.get("/openapi.json").status_code == 200


def test_an_unknown_api_route_is_still_the_error_envelope(built: Path) -> None:
    """Not the SPA's index.html with a 200, which is how a typo becomes a silent no-op."""
    response = client_for(True).get("/api/not-a-route")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "NOT_FOUND"


def test_the_api_works_with_no_web_build_present() -> None:
    """`make check` and CI run without node, and `static/` is gitignored."""
    app = main.create_app(Settings(_env_file=None))
    app.state.mcp = FakeMcp()
    app.state.tasks = {}
    assert TestClient(app, raise_server_exceptions=False).get("/api/health").status_code == 200


def test_the_app_uses_hash_routing_so_deep_links_need_no_server_fallback() -> None:
    """`#/ask` never reaches the server, so there is no route to forget and no 404 to fix.

    Asserted against the source because the alternative — a catch-all that returns
    index.html — is the kind of thing that gets added later and quietly starts swallowing
    mistyped API paths.
    """
    app_source = (REPO_ROOT / "apps" / "web" / "src" / "App.tsx").read_text()
    assert "window.location.hash" in app_source
    assert "href={`#/${name}`}" in app_source
