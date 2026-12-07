"""Exercise the modelscope template through its public and private entry points."""

from contextlib import contextmanager
from importlib import import_module
import json
from threading import Event
from unittest.mock import AsyncMock, Mock
from zipfile import ZipFile

import httpx
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from deploy import workspace_runtime, workspace_snapshots
from deploy.modelscope import hosted as space

CATALOG = "https://modelscope.cn/openapi/v1/studios/owner/reme"
ORIGIN = "https://owner-reme.ms.show"


@pytest.fixture
def hosted_release(tmp_path, monkeypatch):
    """Mount the static assets from a packaged Studio, as the hosting platforms do."""
    version = "1.2.3"
    (tmp_path / "reme-space.json").write_text(json.dumps({"version": version}))
    with ZipFile(tmp_path / f"reme_studio-{version}-py3-none-any.whl", "w") as wheel:
        html = '<div id="root" inert></div><!--space-setup--><script src="/assets/preview.js"></script>'
        wheel.writestr("reme_studio/static/space-preview.html", html)
        wheel.writestr("reme_studio/static/assets/preview.js", "/* preview */")
    monkeypatch.setattr(space, "HERE", tmp_path)


def test_private_entry_restores_before_starting_both_processes(tmp_path, monkeypatch, local_disks):
    """Cold restore precedes the backup process and the normal Studio supervisor."""
    workspace, backup = local_disks
    snapshots = workspace_snapshots.WorkspaceSnapshots(workspace, space.snapshot_store((CATALOG, ORIGIN, str(backup))))
    snapshots.restore()
    (workspace / "memory.md").write_text("owned file")
    snapshots.sync()
    (workspace / "memory.md").unlink()
    workspace.rmdir()
    monkeypatch.setattr(space, "HERE", tmp_path)
    monkeypatch.setenv("LLM_API_KEY", "test")
    monkeypatch.setattr(space, "verify_private", AsyncMock(return_value=True))
    calls = []

    @contextmanager
    def backup_process(entry):
        assert entry == tmp_path / "app.py"
        assert (workspace / "memory.md").read_text() == "owned file"
        calls.append("started")
        yield
        calls.append("stopped")

    supervisor = Mock(side_effect=lambda *_args, **_kwargs: calls.append("served"))
    monkeypatch.setattr(space, "supervise_backup", backup_process)
    monkeypatch.setattr("reme.daemon.supervisor.run_supervised", supervisor)
    space.serve((CATALOG, ORIGIN, str(backup)), template=CATALOG)
    args, kwargs = supervisor.call_args
    assert calls == ["started", "served", "stopped"]
    assert args[0]["workspace_dir"] == str(space.WORKSPACE)
    assert args[1] == {"service": {"host": "0.0.0.0", "port": space.PORT}, "plugins": []}
    assert kwargs["worker"] == (str(tmp_path / "app.py"), "--worker")


def test_backup_process_runs_independently_and_is_reaped(monkeypatch, tmp_path):
    """The outer entry owns the sync process and signals it after ReMe exits."""
    entry = tmp_path / "app.py"
    launched = Event()
    worker = Mock()
    worker.poll.return_value = None

    def launch(command, **options):
        assert command[1:] == [str(entry), "--workspace-writer"]
        assert options["start_new_session"]
        launched.set()
        return worker

    monkeypatch.setattr(workspace_runtime.subprocess, "Popen", launch)
    with space.supervise_backup(entry):
        assert launched.wait(2)
        worker.terminate.assert_not_called()
    worker.terminate.assert_called_once_with()
    worker.wait.assert_called_once()


@pytest.mark.parametrize("mode", [None, "full-access"])
def test_space_codex_mode_and_english_defaults(mode):
    """Foreground and background sessions inherit the owner's Space setting."""
    from reme.config import resolve_app_config

    environment = {"REME_CODEX_SANDBOX": mode} if mode else {}
    config = resolve_app_config(config=str(space.HERE / "reme.yaml"), _environment=environment, log_config=False)
    components = config["components"]
    assert config["language"] == "en"
    assert components["codex_app_server"]["default"]["codex_home"] == ".codex"
    assert components["agent_wrapper"]["default"]["sandbox"] == (mode or "workspace-write")
    assert all(runtime["sandbox"] is None for runtime in components["agent_runtime"].values())
    assert components["agent_manager"]["default"]["runtime_defaults"]["sandbox"] is None


@pytest.fixture(name="local_disks")
def fixture_local_disks(tmp_path, monkeypatch):
    """Use two isolated paths in place of the container overlay and mounted OSSFS."""
    pytest.importorskip("fcntl")
    workspace = tmp_path / "container" / "workspace"
    workspace.mkdir(parents=True)
    backup = tmp_path / "ossfs"
    monkeypatch.setattr(space, "WORKSPACE", workspace)
    monkeypatch.setattr(space, "require_ossfs", lambda path: None)
    return workspace, backup


def test_modelscope_http_worker_uses_local_workspace_without_accessing_ossfs(local_disks, monkeypatch):
    """A warm HTTP worker never opens the backup or registers synchronization jobs."""
    workspace, backup = local_disks
    (workspace / "memory.md").write_text("owned file")
    monkeypatch.setattr(space, "require_ossfs", Mock(side_effect=OSError("OSSFS unavailable")))
    space.restore_workspace(workspace, space.snapshot_store((CATALOG, ORIGIN, str(backup))))
    space.require_ossfs.assert_not_called()

    def build(manager, *_args, configure_app, **_kwargs):
        from reme import Application

        assert (workspace / "memory.md").read_text() == "owned file"
        app = Application(**{**manager.config, "enable_logo": False})
        configure_app(app)
        assert set(app.context.jobs) == set(app.config.jobs)
        return manager

    monkeypatch.setattr("reme.daemon.worker.managed_server", build)
    launch = {"cli_args": {"config": "proactive"}, "env": {}}
    inputs = {"launch": launch, "sources": {}, "dotenv": {}, "run_id": "running", "token": None}
    manager = space.private_server(inputs, {}, None, target=(CATALOG, ORIGIN, str(backup)))
    for cli_args in (
        {"workspace_dir": str(workspace.parent)},
        {"metadata_dir": str(backup)},
        {"components": {"codex_app_server": {"default": {"codex_home": "/tmp/other"}}}},
    ):
        with pytest.raises(ValueError, match="manages its local workspace|codex_home"):
            manager.resolve({"cli_args": cli_args, "env": {}})


@pytest.mark.parametrize("preset", ["proactive", "proactive_as", "proactive_cc"])
@pytest.mark.parametrize("value, enabled", [(None, False), ("true", True), ("false", False)])
def test_hosted_defaults_follow_the_copy_across_presets(local_disks, monkeypatch, preset, value, enabled):
    """Executor presets keep platform defaults and explicit launch overrides."""
    pytest.importorskip("fcntl")
    _, backup = local_disks

    monkeypatch.setattr("reme.daemon.worker.managed_server", lambda manager, *_args, **_kwargs: manager)
    args = {"config": preset}
    launch = {"cli_args": args, "env": {}}
    inputs = {"launch": launch, "sources": {}, "dotenv": {}, "run_id": "running", "token": None}
    environment = {"REME_SPEECH_ENABLED": value} if value else {}
    manager = space.private_server(inputs, environment, None, target=(CATALOG, ORIGIN, str(backup)))
    assert manager.config["timezone"] == "Asia/Shanghai"
    jobs = manager.config["jobs"]
    assert jobs["asr"]["enabled"] is enabled
    assert jobs["tts"]["enabled"] is enabled
    assert all(
        jobs[name]["enabled"] is False
        for name in ("screen_capture_cron", "codex_dialogue_cron", "claude_code_dialogue_cron")
    )
    config, _ = manager.resolve(
        {**launch, "cli_args": {**args, "timezone": "Etc/UTC", "jobs": {"asr": {"enabled": not enabled}}}},
    )
    assert config["timezone"] == "Etc/UTC"
    assert config["jobs"]["asr"]["enabled"] is not enabled
    assert config["jobs"]["tts"]["enabled"] is enabled


def test_hosted_server_omits_signed_request_urls(monkeypatch):
    """Uvicorn's HTTP access and WebSocket handshake logs both include private query strings."""
    monkeypatch.setattr(space, "public_app", lambda target, **kw: None)
    options = {}
    monkeypatch.setattr(space.uvicorn, "run", lambda _app, **kwargs: options.update(kwargs))
    space.serve(None, template=CATALOG)
    assert options["access_log"] is False
    assert options["log_level"] == "warning"


@pytest.mark.usefixtures("hosted_release")
def test_modelscope_copy_uses_the_native_page_control(monkeypatch):
    """Standalone visitors can open the Studio page, where ModelScope handles copy and sign-in."""
    docker = import_module("deploy.modelscope.app")
    monkeypatch.delenv("STUDIO_ID", raising=False)
    monkeypatch.setenv("FC_FUNCTION_NAME", "studio_owner_reme_123_00ab")
    monkeypatch.delenv("STUDIO_HOST", raising=False)
    target = docker.instance()
    assert target[1:] == ("https://owner-reme.ms.show", "/mnt/workspace/reme-data")
    monkeypatch.setenv("STUDIO_ID", "somebody/else")
    assert docker.instance() is None
    with TestClient(space.public_app(target[0])) as client:
        assert client.get("/config").status_code == 404
        assert client.post("/health_check", json={}).status_code in (404, 405)
        preview = client.get("/").text
        assert 'lang="en"' in preview and "<strong>Duplicate</strong>" in preview
        assert "<strong>Private</strong>" in preview and "free CPU" in preview
        assert 'href="https://modelscope.cn/studios/owner/reme"' in preview
        assert "reme-action" not in preview


@pytest.mark.usefixtures("hosted_release")
def test_private_copy_without_key_shows_its_next_step(monkeypatch):
    """A verified private copy without credentials only serves the setup preview."""
    catalog = CATALOG
    monkeypatch.setattr(space, "verify_private", AsyncMock(return_value=True))
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    apps = []
    monkeypatch.setattr(space.uvicorn, "run", lambda app, **kwargs: apps.append(app))
    space.serve((catalog, ORIGIN, "/unused"), template=catalog)
    with TestClient(apps[0]) as client:
        preview = client.get("/").text
        assert 'lang="en"' in preview and "Connect your model" in preview and "LLM_API_KEY" in preview
        assert 'id="root" inert' in preview and "<a " not in preview
        assert client.post("/health_check", json={}).status_code in (404, 405)


@pytest.mark.parametrize("token", ["", "my-instance"])
def test_private_http_lifecycle_and_visibility(tmp_path, monkeypatch, token, local_disks):
    """Exercise Studio and jobs through both token configurations and a visibility change."""
    monkeypatch.setenv("LLM_API_KEY", "test")
    origin = ORIGIN
    ingress = "studio-owner-reme.cn-beijing-vpc.fcapp.run"
    function = "studio_owner_reme_123_abc0"
    monkeypatch.setenv("FC_FUNCTION_NAME", function)
    monkeypatch.setenv("FC_REGION", "cn-beijing")
    workspace, backup = local_disks
    catalog = CATALOG
    monkeypatch.setenv("REME_SERVICE_INFO", "{}")

    assets = tmp_path / "static"
    assets.mkdir()
    (assets / "index.html").write_text("<html>Studio</html>")
    monkeypatch.setenv("REME_WEB_STATIC_DIR", str(assets))
    config = tmp_path / "minimal.yaml"
    config.write_text(
        "service: {backend: http, mcp_enabled: false}\n"
        "jobs:\n"
        "  health_check: {backend: base, steps: [{backend: health_check_step}]}\n"
        "  create_chat_session: {backend: base, steps: []}\n"
        "  stream_check: {backend: stream, steps: []}\n",
    )
    active = {"cli_args": {"config": str(config)}, "env": {}}
    inputs = {
        "launch": active,
        "sources": {"LLM_API_KEY": "system"},
        "dotenv": [],
        "run_id": "old",
        "token": token,
    }
    handoffs = []

    async def restart(*args):
        handoffs.append(args)

    def server():
        return space.private_server(
            inputs,
            {"LLM_API_KEY": "inherited-secret"},
            restart,
            target=(catalog, origin, str(backup)),
        )

    public = False

    def get(url):
        if url == catalog:
            return httpx.Response(200, json={"private": not public})
        return httpx.Response(403 if not public else 200)

    monkeypatch.setattr(httpx.AsyncClient, "get", AsyncMock(side_effect=lambda url, **kw: get(url)))

    initial = server()
    assert not initial.config.access_log and initial.config.log_level == "warning"
    with TestClient(initial.config.app, base_url=origin) as client:
        (workspace / "shutdown.md").write_text("saved locally")
        assert client.request("GET", "/").text == "<html>Studio</html>"
        assert client.request("GET", "/reme-release").text == "development"
        headers = {"X-ReMe-API-Token": token} if token else {}
        (workspace / "session-reference.json").write_text('{"session_id":"new"}')
        assert client.post("/create_chat_session", json={}, headers=headers).json()["success"]
        assert not backup.exists()
        proxy = {
            **headers,
            "host": ingress,
            "x-fc-function-name": function,
            "x-forwarded-host": "owner-reme.ms.show",
            "origin": origin,
        }
        assert client.post("/health_check", json={}, headers=proxy).json()["success"]
        assert (
            client.post("/health_check", json={}, headers={**proxy, "origin": "https://other.test"}).status_code == 403
        )
        if not token:
            for overrides in (
                {"host": "unknown.test"},
                {"host": "studio-owner-reme.cn-shanghai-vpc.fcapp.run"},
                {"x-forwarded-host": "other.ms.show"},
                {"x-fc-function-name": "other"},
            ):
                assert client.post("/health_check", json={}, headers={**proxy, **overrides}).status_code == 403
        if token:
            assert client.post("/health_check", json={}).status_code == 401
        healthy = client.post("/health_check", json={}, headers=headers)
        assert healthy.json()["metadata"]["health"]["healthy"]
        assert healthy.headers["Server-Timing"].startswith("reme_privacy;dur=")
        stream = client.post("/stream_check", json={}, headers=headers)
        assert stream.headers["content-type"].startswith("text/event-stream")
        assert "data:[DONE]" in stream.text
        current = client.post("/get_launch_config", json={}, headers=headers)
        assert current.json()["answer"] == active and "inherited-secret" not in current.text
        assert current.json()["metadata"]["env_fields"]["LLM_API_KEY"]["is_set"]
        if token:
            assert client.post("/get_launch_config", json={}).status_code == 401
        assert client.request("GET", "/health_check", headers={"If-Match": "wrong"}).status_code == 412
        match = {**headers, "If-Match": "old"}
        invalid = {
            "cli_args": {**active["cli_args"], "service": {"port": 9999}},
            "env": {},
        }
        assert client.post("/restart_service", json=invalid, headers=match).status_code == 400
        updated = {
            "cli_args": {**active["cli_args"], "language": "en"},
            "env": {"REME_MODEL_NAME": "updated"},
        }
        accepted = client.post("/restart_service", json=updated, headers=match)
        assert accepted.status_code == 202
        next_id = accepted.json()["answer"]["run_id"]
        assert handoffs == [(updated, {"service": {"host": "0.0.0.0", "port": space.PORT}, "plugins": []}, next_id)]
        assert client.request("GET", "/health_check", headers={"If-Match": next_id}).status_code == 412
        public = True
        assert client.request("GET", "/").status_code == 403
        assert client.post("/get_launch_config", json={}, headers=headers).status_code == 403
        assert client.post("/health_check", json={}, headers=headers).status_code == 403
        with (
            pytest.raises(WebSocketDisconnect) as denied,
            client.websocket_connect("/socket"),
        ):
            pytest.fail("a public copy accepted a WebSocket")
        assert denied.value.code == 1008

    assert not backup.exists()
    public = False
    inputs.update(launch=updated, run_id=next_id)
    with TestClient(server().config.app, base_url=origin) as client:
        assert (workspace / "shutdown.md").read_text() == "saved locally"
        assert client.request("GET", "/health_check", headers={"If-Match": next_id}).json() == {"run_id": next_id}
        assert client.post("/get_launch_config", json={}, headers=headers).json()["answer"] == updated


def test_ambiguous_responses_do_not_confirm_a_private_gateway():
    """A network or routing failure is not proof of private access."""
    assert not space.private_space(httpx.Response(401))
    assert not space.private_space(httpx.Response(404, json=[]))
    assert not space.private_space(httpx.Response(200, json=[]))
    assert not space.private_space(httpx.Response(200, json={"data": None}))
    assert not space.gateway_denies(httpx.Response(200))
    assert not space.gateway_denies(httpx.Response(503))
    assert not space.gateway_denies(httpx.Response(404, text="no route"))


@pytest.mark.asyncio
async def test_modelscope_checks_both_anonymous_gateways(monkeypatch):
    """The browser route and the dedicated API host must both reject anonymous clients."""
    catalog = "https://modelscope.cn/openapi/v1/studios/owner/reme"
    origin = "https://owner-reme.ms.show"
    api = "https://studio-owner-reme.api-inference.modelscope.net"
    responses = {
        catalog: httpx.Response(404, json={"code": "ResourceNotFound"}),
        origin + "/reme-release": httpx.Response(403),
        api + "/reme-release": httpx.Response(401),
    }
    monkeypatch.setattr(
        httpx.AsyncClient,
        "get",
        AsyncMock(side_effect=lambda url, **kw: responses[url]),
    )
    assert await space.verify_private(catalog, origin)
    responses[api + "/reme-release"] = httpx.Response(200)
    assert not await space.verify_private(catalog, origin)
    responses[api + "/reme-release"] = httpx.Response(401)
    responses[origin + "/reme-release"] = httpx.Response(403, json={"Code": 10010101007})
    assert not await space.verify_private(catalog, origin)


@pytest.mark.asyncio
@pytest.mark.parametrize("retry_status", [401, 200, 503])
async def test_modelscope_retries_a_timed_out_privacy_probe_only(retry_status):
    """Each ingress must still prove private access after a transient failure."""
    web = ORIGIN + "/reme-release"
    api = "https://studio-owner-reme.api-inference.modelscope.net/reme-release"
    calls = {CATALOG: 0, web: 0, api: 0}

    def probe(request):
        url = str(request.url)
        calls[url] += 1
        if url == CATALOG:
            return httpx.Response(404, json={"code": "ResourceNotFound"})
        if url == web:
            return httpx.Response(403)
        if calls[url] == 1:
            raise httpx.ReadTimeout("privacy probe timed out", request=request)
        return httpx.Response(retry_status)

    async with httpx.AsyncClient(transport=httpx.MockTransport(probe)) as client:
        assert await space.verify_private(CATALOG, ORIGIN, client=client) == (retry_status == 401)
    assert calls == {CATALOG: 1, web: 1, api: 2}
