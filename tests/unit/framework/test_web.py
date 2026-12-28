"""Pages and jobs use the same service token and public routes."""

from unittest.mock import AsyncMock

import pytest
from fastapi import Request
from fastapi.testclient import TestClient

from reme.app import Application
from reme.app.schema import Response
from reme.app.services import HttpService
from reme.app.services.restart import RestartHandoff, record_restart


@pytest.fixture
def web(tmp_path, monkeypatch):
    monkeypatch.setenv("APPLICATION_TOKEN", "admin-only")
    root = tmp_path / "dist"
    (root / "assets").mkdir(parents=True)
    (root / "index.html").write_text("<h1>Studio</h1>")
    (root / "assets/main-deadbeef.js").write_text("1")
    (tmp_path / "outside").write_text("private")
    return {
        "service": {"web": {"enabled": True, "static_dir": str(root)}, "mcp": {"enabled": False}},
    }


def test_web_credentials_and_navigation(web):
    auth = ("studio", "admin-only")
    admin = {"Authorization": "Bearer admin-only"}
    app = Application(**web)
    assert "admin-only" not in app.runtime_plan.payload
    with TestClient(HttpService(app).api) as client:
        for path in ("/", "/index.html", "/assets/main-deadbeef.js", "/route"):
            assert client.get(path).status_code == 401
        assert client.get("/", auth=auth).headers["cache-control"] == "no-store"
        assert "immutable" in client.get("/assets/main-deadbeef.js", auth=auth).headers["cache-control"]
        nav = {"Accept": "text/html"}
        assert client.get("/route", auth=auth, headers=nav).text == "<h1>Studio</h1>"
        assert client.get("/route", auth=auth).status_code == 404
        for path in (
            "/assets/missing",
            "/missing.js",
            "/api/test",
            "/jobs/test",
            "/mcp",
            "/daemon",
            "/%2e%2e/outside",
        ):
            assert client.get(path, auth=auth, headers=nav).status_code == 404
        assert client.post("/api/version", headers=admin).status_code in {404, 405}
        assert client.post("/jobs/version", auth=auth).status_code == 200
        assert client.post("/jobs/health_check", auth=auth).status_code == 200
        assert client.post("/jobs/health_check", headers=admin).status_code == 200
        result = client.post("/jobs/help", auth=auth).json()
        assert {r["name"] for r in result["answer"]} == set(app.runtime_plan.explain()["http"])
        assert set(result["metadata"]) == {"duration_ms", "request_id"}
        for response in (
            client.post("/jobs/version", headers=admin, json={"bad": True}),
            client.post("/jobs/version", auth=auth, json={"bad": True}),
        ):
            assert response.status_code == 422
            assert response.json()["metadata"]["error"]["code"] == "invalid_request"


def test_navigation_rechecks_symlinks_after_startup(web, tmp_path, symlink):
    with TestClient(HttpService(Application(**web)).api) as client:
        index = tmp_path / "dist/index.html"
        index.unlink()
        symlink(index, tmp_path / "outside")
        symlink(index.parent / "link", tmp_path / "outside")
        for path in ("/", "/route", "/link"):
            response = client.get(path, auth=("studio", "admin-only"), headers={"Accept": "text/html"})
            assert response.status_code == 404


@pytest.mark.parametrize("custom", [False, True])
def test_service_token_required(web, monkeypatch, custom):
    service = web["service"]
    key = "DEMO_TOKEN" if custom else "APPLICATION_TOKEN"
    if custom:
        service["token_env"] = key
    monkeypatch.delenv(key, raising=False)
    with pytest.raises(ValueError, match=key):
        HttpService(Application(**web))
    monkeypatch.setenv(key, "")
    with pytest.raises(ValueError, match=key):
        HttpService(Application(**web))
    token = "shared-service-key"
    monkeypatch.setenv(key, token)
    app = Application(**web)
    assert token not in app.runtime_plan.payload
    assert not hasattr(app.config, "access")
    with TestClient(HttpService(app).api) as client:
        assert client.get("/", auth=("studio", "admin-only")).status_code == 401
        assert client.get("/", auth=("studio", token)).status_code == 200
        for path in ("/jobs/version",):
            assert client.post(path).status_code == 401
            assert client.post(path, headers={"Authorization": "Bearer admin-only"}).status_code == 401
            assert client.post(path, headers={"Authorization": "Bearer " + token}).status_code == 200


def test_web_and_http_expose_the_same_jobs(web):
    app = Application(**web, jobs={"builtin.help": {"expose": False}})
    plan = app.runtime_plan.explain()
    assert plan["web"] == plan["http"]
    with TestClient(HttpService(app).api) as client:
        for credentials in ("Basic c3R1ZGlvOmFkbWluLW9ubHk=", "Bearer admin-only"):
            assert client.post("/jobs/help", headers={"Authorization": credentials}).status_code == 404
            assert client.post("/jobs/version", headers={"Authorization": credentials}).status_code == 200
            assert client.post("/api/version", headers={"Authorization": credentials}).status_code in {
                404,
                405,
            }


def test_web_preflight(web):
    del web["service"]["web"]["static_dir"]
    with pytest.raises(ValueError, match="web_assets"):
        Application(**web)
    with pytest.raises(ValueError, match="MCP path"):
        Application(service={"mcp": {"path": "/api/version"}})


@pytest.mark.parametrize(("status", "body"), [(200, b"next"), (202, b"next"), (200, b"error"), (500, b"next")])
@pytest.mark.parametrize("disconnected", [False, True])
async def test_restart_requires_a_complete_successful_reply(status, body, disconnected):
    daemon = AsyncMock()
    scope = {"type": "http", "method": "POST"}
    receive = AsyncMock(return_value={"type": "http.disconnect" if disconnected else "http.request"})

    async def respond(scope, receive, send):
        receipt = Response(
            metadata={"job": "manage_service", "action": "restart"},
            answer={"state": "reserved", "restart_id": "next"},
        )
        assert record_restart(Request(scope), receipt)
        await send({"type": "http.response.start", "status": status})
        await send({"type": "http.response.body", "body": body, "more_body": True})
        daemon.confirm_restart.assert_not_awaited()
        await send({"type": "http.response.body", "body": b"last"})

    async def write(message):
        daemon.confirm_restart.assert_not_awaited()

    await RestartHandoff(respond, daemon)(scope, receive, write)
    if disconnected or status == 500 or body == b"error":
        daemon.confirm_restart.assert_not_awaited()
    else:
        daemon.confirm_restart.assert_awaited_once_with("next")
