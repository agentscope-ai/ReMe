"""HTTP service coverage for MCP and the optional bundled web workspace."""

import asyncio
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from starlette.middleware.base import BaseHTTPMiddleware

from reme.jobs import SequentialJob, StreamJob
from reme.schema import Response, StreamChunk
from reme.services.http import web as web_static
from reme.services.http import HttpService
from reme.services.http.web import (
    REME_WEB_STATIC_DIR,
    resolve_web_static_dir,
    mount_web,
)


class _FakeApplication:
    def __init__(self) -> None:
        self.config = SimpleNamespace(app_name="ReMe test", workspace_dir="/test", service=SimpleNamespace(jobs=None))
        self.context = SimpleNamespace(metadata={}, components={}, app_config=self.config, jobs={})
        self.started = False
        self.closed = False

    async def __aenter__(self):
        """Record that the application lifespan started."""
        self.started = True
        return self

    async def __aexit__(self, *args) -> None:
        """Record that the application lifespan closed."""
        self.closed = True


def _static_build(tmp_path: Path) -> Path:
    static_dir = tmp_path / "web"
    assets_dir = static_dir / "assets"
    assets_dir.mkdir(parents=True)
    (static_dir / "index.html").write_text(
        "<main>ReMe workspace</main>",
        encoding="utf-8",
    )
    (static_dir / "favicon.svg").write_text("<svg></svg>", encoding="utf-8")
    (assets_dir / "app.js").write_text("console.log('reme')", encoding="utf-8")
    return static_dir


def test_http_service_serves_workspace_without_shadowing_jobs(tmp_path: Path) -> None:
    """Serve workspace files and preserve explicitly registered job routes."""
    static_dir = _static_build(tmp_path)
    app = _FakeApplication()
    service = HttpService(web_enabled=True, web_static_dir=str(static_dir))
    service.build_service(app)  # type: ignore[arg-type]

    @service.api.post("/status")
    async def status():
        return {"success": True}

    service._public_routes.extend(mount_web(service.api, service.web_static_dir))  # type: ignore[arg-type]

    with TestClient(service.api, base_url="http://localhost") as client:
        assert client.get("/").text == "<main>ReMe workspace</main>"
        assert client.get("/memory/topic").text == "<main>ReMe workspace</main>"
        assert client.get("/favicon.svg").text == "<svg></svg>"
        assert client.get("/assets/app.js").text == "console.log('reme')"
        assert client.post("/status").json() == {"success": True}
        assert client.get("/status").status_code == 405
        assert client.get("/status").headers["allow"] == "POST"
        assert client.get("/").headers["cache-control"] == "no-cache, no-store, must-revalidate"

    assert app.started is True
    assert app.closed is True


@pytest.mark.parametrize("token", [None, "", "   ", " secret "])
def test_instance_token_protects_api_before_dispatch_and_leaves_studio_public(tmp_path, monkeypatch, token):
    """Cover the optional credential on data routes and the public Studio shell."""
    if token is None:
        monkeypatch.delenv("REME_API_TOKEN", raising=False)
    else:
        monkeypatch.setenv("REME_API_TOKEN", token)
    service = HttpService(web_enabled=True, web_static_dir=str(_static_build(tmp_path)))
    app = _FakeApplication()
    service.build_service(app)
    calls = []

    @service.api.post("/work")
    async def work():
        calls.append(True)
        return {"ok": True}

    service.add_job(StreamJob(name="stream"))
    service._public_routes.extend(mount_web(service.api, service.web_static_dir))
    with TestClient(service.api, base_url="http://localhost") as client:
        assert client.get("/").status_code == client.get("/assets/app.js").status_code == 200
        expected = 401 if token and token.strip() else 200
        for headers in ({}, {"X-ReMe-API-Token": "wrong"}):
            assert client.post("/work", headers=headers).status_code == expected
            assert client.get("/docs", headers=headers).status_code == expected
            assert client.get("/openapi.json", headers=headers).status_code == expected
        if expected == 401:
            assert not calls
            assert client.post("/stream", json={}).status_code == 401
        headers = {"X-ReMe-API-Token": "secret"}
        assert client.post("/work", headers=headers).json() == {"ok": True}
        stream = client.post("/stream", headers=headers, json={})
        assert stream.status_code == 200 and "data:[DONE]" in stream.text


def test_http_injects_scope_and_rejects_conflicts_before_dispatch():
    """JSON and SSE receive the same trusted arguments as embedded tools."""
    calls = []

    class Json(SequentialJob):
        async def __call__(self, **kwargs):
            calls.append(kwargs)
            return Response(answer="ok")

    class Stream(StreamJob):
        async def __call__(self, stream_queue, **kwargs):
            calls.append(kwargs)
            await stream_queue.put(StreamChunk(chunk_type="done", done=True))

    injected = {"_allowed_paths": ["remefs://daily"], "tenant": "local"}
    service = HttpService(mcp_enabled=False, injected_job_kwargs=injected, api_token="")
    service.build_service(_FakeApplication())
    service.add_job(Json(name="read"))
    service.add_job(Stream(name="chat"))
    with TestClient(service.api, base_url="http://localhost") as client:
        for route in ("/read", "/chat"):
            assert client.post(route, json={"_allowed_paths": []}).status_code == 422
            assert client.post(route, json={"tenant": "other"}).status_code == 422
            assert client.post(route, json={"query": "ok"}).status_code == 200
    assert calls == [{**injected, "query": "ok"}] * 2


def test_http_service_can_disable_workspace(tmp_path: Path) -> None:
    """Leave the root route unregistered when workspace serving is disabled."""
    app = _FakeApplication()
    service = HttpService(
        web_enabled=False,
        web_static_dir=str(_static_build(tmp_path)),
    )
    service.build_server(app)

    with TestClient(service.api, base_url="http://localhost") as client:
        assert client.get("/").status_code == 404


def test_http_service_exposes_non_stream_jobs_as_mcp_tools() -> None:
    """The HTTP backend exposes the same non-stream Job instance through MCP."""

    async def run() -> None:
        service = HttpService(web_enabled=False)
        service.build_service(_FakeApplication())  # type: ignore[arg-type]
        job = SequentialJob(name="search", description="Search memories")

        assert service.add_job(job) is True
        assert service.mcp_server is not None
        assert await service.mcp_server.get_tool("reme_search") is not None
        assert any(route.path == "/search" for route in service.api.routes)

    asyncio.run(run())


def test_http_service_skips_stream_jobs_for_mcp() -> None:
    """Stream jobs remain available over HTTP SSE without becoming MCP tools."""

    async def run() -> None:
        service = HttpService(web_enabled=False)
        service.build_service(_FakeApplication())  # type: ignore[arg-type]

        assert service.add_job(StreamJob(name="stream")) is True
        assert service.mcp_server is not None
        assert await service.mcp_server.get_tool("reme_stream") is None
        assert any(route.path == "/stream" for route in service.api.routes)

    asyncio.run(run())


def test_http_service_uses_exact_mcp_path_and_runs_one_application_lifespan() -> None:
    """Serve MCP at /mcp while starting and closing the shared Application once."""

    class CountingApplication(_FakeApplication):
        """Record how often the shared Application lifecycle is entered."""

        def __init__(self) -> None:
            super().__init__()
            self.start_count = 0
            self.close_count = 0

        async def __aenter__(self):
            self.start_count += 1
            return self

        async def __aexit__(self, *args) -> None:
            self.close_count += 1

    app = CountingApplication()
    service = HttpService(web_enabled=False)
    service.build_service(app)  # type: ignore[arg-type]
    mcp_server = service.mcp_server

    class VerifyFastMCPAppMiddleware(BaseHTTPMiddleware):
        """Prove requests retain FastMCP middleware and application state."""

        async def dispatch(self, request, call_next):
            """Verify the child app context and mark its response."""
            assert request.app.state.fastmcp_server is mcp_server
            response = await call_next(request)
            response.headers["X-FastMCP-Middleware"] = "preserved"
            return response

    service.mcp_app.add_middleware(VerifyFastMCPAppMiddleware)

    with TestClient(service.api, base_url="http://localhost", follow_redirects=False) as client:
        response = client.post(
            "/mcp",
            headers={
                "Accept": "application/json, text/event-stream",
                "Content-Type": "application/json",
            },
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "test", "version": "1"},
                },
            },
        )
        assert response.status_code == 200
        assert '"serverInfo"' in response.text
        assert response.headers["X-FastMCP-Middleware"] == "preserved"
        assert client.post("/mcp/mcp", json={}).status_code == 404

    assert app.start_count == 1
    assert app.close_count == 1


def test_http_service_can_disable_mcp() -> None:
    """Allow deployments to retain the legacy HTTP-only surface explicitly."""
    service = HttpService(web_enabled=False, mcp_enabled=False)
    service.build_service(_FakeApplication())  # type: ignore[arg-type]

    with TestClient(service.api, base_url="http://localhost") as client:
        assert client.post("/mcp", json={}).status_code == 404


def test_http_service_rejects_invalid_or_conflicting_mcp_paths() -> None:
    """Reject paths that shadow built-ins and jobs that shadow the MCP endpoint."""
    for path in (
        "mcp",
        "/",
        "/mcp/",
        "/docs",
        "/{rest:path}",
        "/mcp?mode=test",
        "/mcp#fragment",
        "/mcp%2Fv2",
        "/mcp%20v2",
        "/mcp%252Fv2",
        "/mcp path",
        "/mcp//nested",
        "/mcp/../nested",
    ):
        with pytest.raises(ValueError, match="mcp_path"):
            HttpService(mcp_path=path)

    service = HttpService(web_enabled=False)
    service.build_service(_FakeApplication())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="conflicts with the MCP endpoint"):
        service.add_job(SequentialJob(name="mcp"))


def test_http_service_fails_startup_preflight_for_mcp_job_conflict() -> None:
    """Reject reserved-route conflicts during service registration."""
    service = HttpService(web_enabled=False)
    service.build_service(_FakeApplication())  # type: ignore[arg-type]
    app = _FakeApplication()
    app.context.jobs["mcp"] = SequentialJob(name="mcp")

    with pytest.raises(ValueError, match="conflicts with the MCP endpoint"):
        service.add_jobs(app)


def test_http_service_ignores_disabled_mcp_job_conflict() -> None:
    """A disabled job does not reserve a service route."""
    service = HttpService(web_enabled=False)
    service.build_service(_FakeApplication())  # type: ignore[arg-type]
    app = _FakeApplication()
    app.context.jobs["mcp"] = SequentialJob(name="mcp", enabled=False)

    service.add_jobs(app)


def test_http_service_does_not_serve_symlinks_outside_static_dir(
    tmp_path: Path,
) -> None:
    """Do not expose files reached through symlinks outside the static build."""
    static_dir = _static_build(tmp_path)
    secret_file = tmp_path / "secret.txt"
    secret_file.write_text("private", encoding="utf-8")
    try:
        (static_dir / "escape.txt").symlink_to(secret_file)
    except OSError as error:
        pytest.skip(f"Symbolic links are unavailable: {error}")

    app = _FakeApplication()
    service = HttpService(web_enabled=True, web_static_dir=str(static_dir))
    service.build_server(app)

    with TestClient(service.api, base_url="http://localhost") as client:
        assert client.get("/escape.txt").text == "<main>ReMe workspace</main>"


def test_static_dir_configuration_precedes_environment(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """Prefer an explicit static directory over the environment setting."""
    configured = _static_build(tmp_path / "configured")
    environment = _static_build(tmp_path / "environment")
    monkeypatch.setenv(REME_WEB_STATIC_DIR, str(environment))

    assert resolve_web_static_dir(str(configured)) == configured.resolve()
    assert resolve_web_static_dir() == environment.resolve()


def test_static_dir_uses_optional_studio_package(monkeypatch, tmp_path: Path) -> None:
    """Use static assets supplied by the separately installed Studio wheel."""
    static_dir = _static_build(tmp_path / "studio")
    studio = ModuleType("reme_studio")
    studio.static_dir = lambda: static_dir  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "reme_studio", studio)

    assert resolve_web_static_dir() == static_dir.resolve()


def test_static_dir_uses_repository_build_from_another_directory(monkeypatch, tmp_path: Path) -> None:
    """Resolve the source-tree build even when the caller starts outside the repository."""
    repository = tmp_path / "checkout"
    static_dir = repository / "reme_studio" / "web" / "dist-static"
    static_dir.mkdir(parents=True)
    (static_dir / "index.html").write_text("<main>Studio</main>", encoding="utf-8")
    monkeypatch.setattr(web_static, "__file__", str(repository / "reme" / "services" / "http" / "web.py"))
    monkeypatch.setattr(web_static, "_packaged_studio_dir", lambda: None)
    monkeypatch.delenv(REME_WEB_STATIC_DIR, raising=False)
    monkeypatch.chdir(tmp_path)

    assert resolve_web_static_dir() == static_dir.resolve()


def test_proxy_origin_accepts_only_the_configured_studio(monkeypatch):
    """Only the configured public browser origin and the Android host can unlock the backend."""
    monkeypatch.setenv("REME_API_TOKEN", "test")
    service = HttpService(host="0.0.0.0", public_origins=["https://studio.example.org"], mcp_enabled=False)
    service.build_service(_FakeApplication())
    with TestClient(service.api, base_url="http://internal-proxy:7860") as client:
        for origin, expected in [
            ("https://studio.example.org", 200),
            ("https://appassets.androidplatform.net", 200),
            ("https://other.example.org", 403),
        ]:
            assert (
                client.get("/openapi.json", headers={"origin": origin, "X-ReMe-API-Token": "test"}).status_code
                == expected
            )
        assert client.get("/openapi.json", headers={"origin": "https://studio.example.org"}).status_code == 401


def test_tokenless_access_requires_an_explicit_host(monkeypatch):
    """Only hosts listed in public_origins are accepted without a token."""
    monkeypatch.delenv("REME_API_TOKEN", raising=False)
    origins = ["https://studio.example.org", "https://api.example.org"]
    service = HttpService(host="0.0.0.0", public_origins=origins, mcp_enabled=False)
    service.build_service(_FakeApplication())
    with TestClient(service.api) as client:
        for origin in origins:
            assert client.get("/openapi.json", headers={"host": origin.removeprefix("https://")}).status_code == 200
        assert client.get("/openapi.json", headers={"host": "other.example.org"}).status_code == 403


@pytest.mark.parametrize("origin", ["http://example.org", "https://example.org/path", "https://user@example.org"])
def test_invalid_proxy_origins_fail_before_serving(origin):
    """Trusted origins must be complete HTTPS origins without credentials or paths."""
    service = HttpService(public_origins=[origin], mcp_enabled=False)
    service.build_service(_FakeApplication())
    with pytest.raises(ValueError, match="public_origins"), TestClient(service.api):
        pass
