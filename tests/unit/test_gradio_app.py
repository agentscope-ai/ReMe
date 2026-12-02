"""Exercise the public template and the private Studio through the real Gradio mount."""

from importlib import import_module
import json
from zipfile import ZipFile

import httpx
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

pytest.importorskip("gradio", minversion="6.29.1")
space = import_module("deploy.gradio.app")

CATALOG = "https://huggingface.co/api/spaces/owner/reme"
ORIGIN = "https://owner-reme.hf.space"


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


def test_hf_identity_uses_platform_environment(monkeypatch):
    """Use the platform's canonical host even when a custom domain is also configured."""
    monkeypatch.setenv("HF_SPACE_ID", "owner/reme")
    monkeypatch.setenv("HF_SPACE_HOST", "owner-reme.hf.space,custom.example.org")
    assert space.instance()[:2] == (CATALOG, ORIGIN)
    monkeypatch.setenv("SPACE_ID", "other/reme")
    assert space.instance() is None
    monkeypatch.delenv("SPACE_ID")
    monkeypatch.setenv("HF_SPACE_HOST", "unrelated.example.org")
    assert space.instance() is None


def test_private_entry_preserves_the_supervisor_contract(tmp_path, monkeypatch):
    """A cloud worker uses the same listener and plugin handoff as local Studio."""
    monkeypatch.setattr(space, "HERE", tmp_path)
    monkeypatch.setenv("LLM_API_KEY", "test")
    monkeypatch.setattr(space, "instance", lambda: (CATALOG, ORIGIN, str(tmp_path)))
    monkeypatch.setattr(space, "verify_private", lambda *_: True)
    calls = []
    monkeypatch.setattr("reme.daemon.supervisor.run_supervised", lambda *args, **kwargs: calls.append((args, kwargs)))
    space.serve()
    args, kwargs = calls[0]
    assert args[1] == {"service": {"host": "0.0.0.0", "port": space.PORT}, "plugins": []}
    assert kwargs["worker"] == (str(tmp_path / "app.py"), "--worker")


@pytest.mark.parametrize("mode", [None, "full-access"])
def test_space_codex_mode_and_english_defaults(mode):
    """Foreground and background sessions inherit the owner's Space setting."""
    from reme.config import resolve_app_config

    environment = {"REME_CODEX_SANDBOX": mode} if mode else {}
    config = resolve_app_config(config=str(space.HERE / "reme.yaml"), _environment=environment, log_config=False)
    components = config["components"]
    assert config["language"] == "en"
    assert components["agent_wrapper"]["default"]["sandbox"] == (mode or "workspace-write")
    assert all(runtime["sandbox"] is None for runtime in components["agent_runtime"].values())
    assert components["agent_manager"]["default"]["runtime_defaults"]["sandbox"] is None


def test_hosted_server_omits_signed_request_urls(monkeypatch):
    """Uvicorn's HTTP access and WebSocket handshake logs both include private query strings."""
    monkeypatch.setattr(space, "instance", lambda: None)
    monkeypatch.setattr(space, "public_app", lambda target, **kw: None)
    options = {}
    monkeypatch.setattr(space.uvicorn, "run", lambda _app, **kwargs: options.update(kwargs))
    space.serve()
    assert options["access_log"] is False
    assert options["log_level"] == "warning"


@pytest.mark.usefixtures("hosted_release")
def test_public_template_has_no_workspace(monkeypatch):
    """Opening the public page must never construct an application."""
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setenv("GRADIO_SSR_MODE", "True")
    monkeypatch.setattr(space, "verify_private", lambda *_: False)
    monkeypatch.setenv("HF_SPACE_ID", "owner/reme")
    monkeypatch.setenv("HF_SPACE_HOST", "owner-reme.hf.space")
    monkeypatch.setattr(
        "gradio.routes.start_node_server",
        lambda **kw: pytest.fail("SSR took the app port"),
    )
    apps = []
    monkeypatch.setattr(space.uvicorn, "run", lambda app, **kwargs: apps.append(app))
    space.serve()
    with TestClient(apps[0]) as client:
        assert client.get("/").status_code == 200
        preview = client.get("/").text
        assert 'id="root" inert' in preview
        assert client.get("/assets/preview.js").text == "/* preview */"
        # ModelScope builds its outer page from Gradio config instead of the app's root HTML.
        component = next(c for c in client.get("/config").json()["components"] if c["type"] == "html")
        assert 'src="/studio-preview"' in component["props"]["value"]
        assert client.get("/studio-preview").text == preview
        assert 'href="https://huggingface.co/spaces/owner/reme?duplicate=true"' in preview
        assert 'target="_blank"' in preview and "LLM_API_KEY" in preview
        assert len(client.get("/reme-release").text) == 64
        for path in ("/health_check", "/get_launch_config", "/restart_service"):
            assert client.post(path, json={}).status_code in (404, 405)


@pytest.mark.usefixtures("hosted_release")
def test_modelscope_copy_uses_the_native_page_control(monkeypatch):
    """Standalone visitors can open the Studio page, where ModelScope handles copy and sign-in."""
    monkeypatch.setenv("STUDIO_ID", "owner/reme")
    monkeypatch.delenv("STUDIO_HOST", raising=False)
    with TestClient(space.public_app(space.modelscope_instance())) as client:
        preview = client.get("/").text
        assert "右上角点击<strong>「复制」</strong>" in preview
        assert "<strong>「非公开」</strong>" in preview
        assert 'href="https://modelscope.cn/studios/owner/reme"' in preview
        assert "reme-action" not in preview


@pytest.mark.parametrize(
    ("catalog", "heading"),
    [(CATALOG, "Connect your model"), ("https://modelscope.cn/openapi/v1/studios/owner/reme", "添加密钥")],
)
@pytest.mark.usefixtures("hosted_release")
def test_private_copy_without_key_shows_its_next_step(monkeypatch, catalog, heading):
    """A verified private copy without credentials only serves the setup preview."""
    monkeypatch.setattr(space, "instance", lambda: (catalog, ORIGIN, "/unused"))
    monkeypatch.setattr(space, "verify_private", lambda *_: True)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    apps = []
    monkeypatch.setattr(space.uvicorn, "run", lambda app, **kwargs: apps.append(app))
    space.serve()
    with TestClient(apps[0]) as client:
        preview = client.get("/").text
        assert heading in preview and "LLM_API_KEY" in preview
        assert 'id="root" inert' in preview and "<a " not in preview
        assert client.post("/health_check", json={}).status_code in (404, 405)


@pytest.mark.parametrize("token", ["", "my-instance"])
def test_private_http_lifecycle_and_visibility(tmp_path, monkeypatch, token):
    """Exercise Studio and jobs through both token configurations and a visibility change."""
    monkeypatch.setenv("LLM_API_KEY", "test")
    monkeypatch.setenv("REME_SERVICE_INFO", "{}")
    monkeypatch.setattr(space, "instance", lambda: (CATALOG, ORIGIN, str(tmp_path)))
    assets = tmp_path / "static"
    assets.mkdir()
    (assets / "index.html").write_text("<html>Studio</html>")
    monkeypatch.setenv("REME_WEB_STATIC_DIR", str(assets))
    config = tmp_path / "minimal.yaml"
    config.write_text(
        "service: {backend: http, mcp_enabled: false}\n"
        "jobs:\n"
        "  health_check: {backend: base, steps: [{backend: health_check_step}]}\n"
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

    def server():
        return space.private_server(
            inputs,
            {"LLM_API_KEY": "inherited-secret"},
            lambda *args: handoffs.append(args),
        )

    public = False

    def get(url):
        if url == CATALOG:
            return httpx.Response(200, json={"private": not public})
        return httpx.Response(403 if not public else 200)

    monkeypatch.setattr(httpx.Client, "get", lambda self, url, **kw: get(url))

    initial = server()
    assert not initial.config.access_log and initial.config.log_level == "warning"
    with TestClient(initial.config.app, base_url=ORIGIN) as client:
        assert client.request("GET", "/").text == "<html>Studio</html>"
        assert client.request("GET", "/reme-release").text == "development"
        headers = {"X-ReMe-API-Token": token} if token else {}
        if token:
            assert client.post("/health_check", json={}).status_code == 401
        assert client.post("/health_check", json={}, headers=headers).json()["metadata"]["health"]["healthy"]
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
        assert client.post("/get_launch_config", json={}, headers=headers).status_code == 403
        assert client.post("/health_check", json={}, headers=headers).status_code == 403
        with (
            pytest.raises(WebSocketDisconnect) as denied,
            client.websocket_connect("/gradio/queue"),
        ):
            pytest.fail("a public copy accepted a WebSocket")
        assert denied.value.code == 1008

    public = False
    inputs.update(launch=updated, run_id=next_id)
    with TestClient(server().config.app, base_url=ORIGIN) as client:
        assert client.request("GET", "/health_check", headers={"If-Match": next_id}).json() == {"run_id": next_id}
        assert client.post("/get_launch_config", json={}, headers=headers).json()["answer"] == updated


def test_ambiguous_responses_do_not_confirm_a_private_gateway():
    """A network or routing failure is not proof of private access."""
    assert not space.private_space(CATALOG, httpx.Response(401))
    assert not space.private_space(CATALOG, httpx.Response(200, json=[]))
    assert not space.private_space(CATALOG, httpx.Response(200, json={"data": None}))
    assert not space.gateway_denies(ORIGIN, httpx.Response(200))
    assert not space.gateway_denies(ORIGIN, httpx.Response(503))
    assert not space.gateway_denies(ORIGIN, httpx.Response(404, text="no route"))


def test_modelscope_checks_both_anonymous_gateways(monkeypatch):
    """The browser route and the dedicated API host must both reject anonymous clients."""
    catalog = "https://modelscope.cn/openapi/v1/studios/owner/reme"
    origin = "https://owner-reme.ms.show"
    api = "https://studio-owner-reme.api-inference.modelscope.net"
    responses = {
        catalog: httpx.Response(404, json={"code": "ResourceNotFound"}),
        origin + "/reme-release": httpx.Response(403),
        api + "/reme-release": httpx.Response(401),
    }
    monkeypatch.setattr(httpx.Client, "get", lambda _, url, **kw: responses[url])
    assert space.verify_private(catalog, origin)
    responses[api + "/reme-release"] = httpx.Response(200)
    assert not space.verify_private(catalog, origin)
    responses[api + "/reme-release"] = httpx.Response(401)
    responses[origin + "/reme-release"] = httpx.Response(403, json={"Code": 10010101007})
    assert not space.verify_private(catalog, origin)


@pytest.mark.usefixtures("hosted_release")
def test_gradio_mount_uses_the_sdk_hook_installed_by_page_creation(monkeypatch):
    """ZeroGPU registers its mount hook while the first GPU handler is created."""
    create_page = space.gradio_page
    mount = space.gr.mount_gradio_app
    calls = []

    def page(**kwargs):
        result = create_page(**kwargs)

        def patched_mount(*args, **kwargs):
            calls.append(True)
            return mount(*args, **kwargs)

        monkeypatch.setattr(space.gr, "mount_gradio_app", patched_mount)
        return result

    monkeypatch.setattr(space, "gradio_page", page)
    space.public_app(None)
    assert calls == [True]
