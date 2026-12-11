"""Focused tests for the external Hermes memory-provider plugin."""

# pylint: disable=missing-class-docstring,missing-function-docstring
# pylint: disable=protected-access,redefined-outer-name,wrong-import-position,unused-import

from __future__ import annotations

import sys
import types
import contextvars
import http.server
import importlib
import json
import threading
import time

from dataclasses import dataclass
from pathlib import Path

import pytest

pytestmark = pytest.mark.external_plugin

_PLUGIN_PARENT = Path(__file__).resolve().parents[2] / "integrations"
if str(_PLUGIN_PARENT) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_PARENT))


try:
    import agent.memory_provider  # type: ignore[import-not-found]  # noqa: F401
except ImportError:
    agent_module = types.ModuleType("agent")
    memory_provider_module = types.ModuleType("agent.memory_provider")

    class MemoryProvider:
        """Minimal Hermes contract used when hermes-agent is not installed."""

    @dataclass(frozen=True)
    class RecallStatus:
        provider_label: str
        count: int
        glyph: str = "🧠"

    memory_provider_module.MemoryProvider = MemoryProvider
    memory_provider_module.RecallStatus = RecallStatus
    agent_module.memory_provider = memory_provider_module
    sys.modules["agent"] = agent_module
    sys.modules["agent.memory_provider"] = memory_provider_module

PLUGIN_MODULE = importlib.import_module("hermes_agent")
CONFIG_MODULE = importlib.import_module("hermes_agent.config")
CLIENT_MODULE = importlib.import_module("hermes_agent.client")

ReMeMemoryProvider = PLUGIN_MODULE.ReMeMemoryProvider
ReMeConfig = CONFIG_MODULE.ReMeConfig
ReMeConfigError = CONFIG_MODULE.ReMeConfigError
config_path = CONFIG_MODULE.config_path
load_config = CONFIG_MODULE.load_config
parse_config = CONFIG_MODULE.parse_config
save_config = CONFIG_MODULE.save_config
ReMeHttpClient = CLIENT_MODULE.ReMeHttpClient
ReMeServiceError = CLIENT_MODULE.ReMeServiceError
scoped_session_id = PLUGIN_MODULE._scoped_session_id


@pytest.fixture
def reme_http_server():
    requests = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            requests.append((self.path, json.loads(body)))
            action = self.path.rsplit("/", 1)[-1]

            if action == "slow":
                time.sleep(0.3)
            if action == "server_error" or self.path == "/server_error/health_check":
                self.send_response(503)
                self.end_headers()
                self.wfile.write(b"temporarily unavailable")
                return
            if action == "invalid_json":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"not-json")
                return

            responses = {
                "health_check": {"success": True, "metadata": {"health": {"healthy": True}}},
                "auto_memory": {"success": True},
                "failed": {"success": False, "answer": "search failed"},
                "list": [],
                "search": {"success": True, "answer": "remembered", "metadata": {"counts": {"returned": 2}}},
                "slow": {"success": True, "answer": "late", "metadata": {}},
            }
            payload = json.dumps(responses[action]).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            try:
                self.wfile.write(payload)
            except BrokenPipeError:
                pass

        def log_message(self, _format, *_args):
            return

    class Server(http.server.ThreadingHTTPServer):
        daemon_threads = True

    server = Server(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_config_defaults_to_http(tmp_path):
    config = load_config(tmp_path)

    assert config.endpoint == "http://127.0.0.1:2333"


def test_provider_schema_exposes_http_and_recall_settings():
    fields = {field["key"]: field for field in ReMeMemoryProvider().get_config_schema()}

    assert set(fields) == {
        "endpoint",
        "recall_limit",
        "recall_timeout",
        "request_timeout",
        "health_timeout",
        "health_retry_seconds",
        "shutdown_timeout",
    }
    assert fields["endpoint"]["required"]


def test_current_config_precedes_legacy(tmp_path):
    (tmp_path / "reme.json").write_text(
        '{"endpoint": "http://legacy:1"}',
        encoding="utf-8",
    )
    current = config_path(tmp_path)
    current.parent.mkdir()
    current.write_text('{"endpoint": "http://current:2"}', encoding="utf-8")

    assert load_config(tmp_path).endpoint == "http://current:2"


def test_legacy_config_requires_an_explicit_endpoint(tmp_path):
    (tmp_path / "reme.json").write_text('{"endpoint":"http://legacy:2444"}', encoding="utf-8")
    with pytest.raises(ReMeConfigError, match="set 'endpoint'"):
        load_config(tmp_path)


def test_legacy_embedded_mode_cannot_redirect_a_partial_profile_to_http(tmp_path):
    (tmp_path / "reme.json").write_text('{"mode":"embedded","workspace_dir":"memory"}', encoding="utf-8")
    path = config_path(tmp_path)
    path.parent.mkdir()
    path.write_text('{"endpoint":"http://localhost:2444"}', encoding="utf-8")
    with pytest.raises(ReMeConfigError, match="reme.json"):
        load_config(tmp_path)


def test_old_embedded_profile_requires_an_explicit_http_endpoint(tmp_path, reme_http_server):
    endpoint, requests = reme_http_server
    path = config_path(tmp_path)
    path.parent.mkdir()
    path.write_text(
        json.dumps({"mode": "embedded", "workspace_dir": str(tmp_path), "endpoint": endpoint}),
        encoding="utf-8",
    )
    provider = ReMeMemoryProvider()
    provider.initialize("session", hermes_home=tmp_path)
    assert "ReMe HTTP service" in provider.unavailable_reason()
    assert provider.prefetch("query") == ""
    provider.sync_turn("hello", "hi")
    assert requests == []

    before = path.read_bytes()
    with pytest.raises(ReMeServiceError, match="HTTP 503"):
        provider.save_config({"endpoint": endpoint + "/server_error"}, tmp_path)
    assert path.read_bytes() == before
    provider.save_config({"endpoint": endpoint}, tmp_path)
    assert "mode" not in json.loads(path.read_text(encoding="utf-8"))
    assert load_config(tmp_path).endpoint == endpoint
    assert [path for path, _ in requests] == ["/server_error/health_check", "/health_check"]


@pytest.mark.parametrize("value", [True, float("nan"), float("inf"), float("-inf")])
def test_config_rejects_invalid_timeouts(value):
    with pytest.raises(ReMeConfigError, match="positive number"):
        parse_config({"request_timeout": value})


@pytest.mark.parametrize(
    "endpoint",
    [
        "http://user:secret@127.0.0.1:2333",
        "http://127.0.0.1:2333?token=secret",
        "http://127.0.0.1:2333#fragment",
        "http://127.0.0.1:invalid",
    ],
)
def test_config_and_client_reject_unsafe_endpoint_shapes(endpoint):
    with pytest.raises(ReMeConfigError, match="absolute http"):
        parse_config({"endpoint": endpoint})
    with pytest.raises(ValueError, match="absolute http"):
        ReMeHttpClient(endpoint, timeout=1)


def test_http_client_round_trip_sends_json_payload(reme_http_server):
    endpoint, requests = reme_http_server

    result = ReMeHttpClient(endpoint, timeout=1).call(
        "search",
        {"query": "project decision", "limit": 3},
    )

    assert result["answer"] == "remembered"
    assert requests == [("/search", {"query": "project decision", "limit": 3})]


@pytest.mark.parametrize(
    ("action", "message"),
    [
        ("server_error", "HTTP 503"),
        ("invalid_json", "invalid JSON"),
        ("failed", "search failed"),
        ("list", "non-object"),
    ],
)
def test_http_client_rejects_invalid_service_responses(reme_http_server, action, message):
    endpoint, _ = reme_http_server

    with pytest.raises(ReMeServiceError, match=message):
        ReMeHttpClient(endpoint, timeout=1).call(action)


def test_http_client_enforces_request_timeout(reme_http_server):
    endpoint, _ = reme_http_server

    with pytest.raises(ReMeServiceError):
        ReMeHttpClient(endpoint, timeout=1).call("slow", timeout=0.1)


def test_http_client_respects_remaining_recall_budget(monkeypatch):
    def check_timeout(_request, *, timeout):
        assert timeout == 0.012
        raise TimeoutError("deadline")

    monkeypatch.setattr(CLIENT_MODULE.urllib.request, "urlopen", check_timeout)
    with pytest.raises(ReMeServiceError, match="deadline"):
        ReMeHttpClient("http://localhost", timeout=2).call("search", timeout=0.012)


def test_http_client_requires_semantically_healthy_response(reme_http_server):
    endpoint, _ = reme_http_server
    client = ReMeHttpClient(endpoint, timeout=1)
    client.call = lambda *args, **kwargs: {"success": True, "metadata": {"health": {"healthy": False}}}
    with pytest.raises(ReMeServiceError, match="healthy component snapshot"):
        client.health(timeout=1)


def test_save_config_uses_dashboard_layout_and_private_permissions(tmp_path, reme_http_server):
    endpoint, _ = reme_http_server
    saved = save_config({"endpoint": endpoint, "recall_limit": 7}, tmp_path)
    path = config_path(tmp_path)

    assert saved.recall_limit == 7
    assert path.is_file()
    # Windows chmod only controls the read-only flag, not POSIX permission bits.
    if sys.platform != "win32":
        assert path.stat().st_mode & 0o777 == 0o600


def test_provider_recalls_and_writes_over_http(tmp_path, reme_http_server):
    endpoint, requests = reme_http_server
    provider = ReMeMemoryProvider()
    provider.save_config({"endpoint": endpoint, "recall_limit": 3}, tmp_path)
    provider.initialize("session/one", hermes_home=tmp_path, agent_identity="work")
    assert provider.prefetch("project decision") == "remembered"
    assert provider.recall_status().provider_label == "ReMe"
    assert provider.recall_status().count == 2
    provider.sync_turn("hello", "hi")
    provider.shutdown()

    assert [path for path, _ in requests] == ["/health_check", "/health_check", "/search", "/auto_memory"]
    assert requests[2][1] == {"query": "project decision", "limit": 3}
    assert requests[3][1] == {
        "session_id": scoped_session_id("work", "session/one"),
        "messages": [
            {"name": "user", "role": "user", "content": "hello"},
            {"name": "assistant", "role": "assistant", "content": "hi"},
        ],
    }


def test_session_scope_distinguishes_profiles_and_ambiguous_names():
    assert scoped_session_id("profile/a", "session") != scoped_session_id(
        "profile-a",
        "session",
    )
    assert scoped_session_id("profile", "session/a") != scoped_session_id(
        "profile",
        "session-a",
    )


def test_reinitialize_replaces_endpoint_and_disables_writes_on_bad_config(tmp_path, reme_http_server):
    endpoint, requests = reme_http_server
    provider = ReMeMemoryProvider()
    path = config_path(tmp_path)
    path.parent.mkdir()
    path.write_text(json.dumps({"endpoint": endpoint}), encoding="utf-8")
    provider.initialize("first", hermes_home=tmp_path)
    path.write_text(json.dumps({"endpoint": endpoint + "/next"}), encoding="utf-8")
    provider.initialize("second", hermes_home=tmp_path)
    assert provider.prefetch("query") == "remembered"

    path.write_bytes(b"\xff")
    provider.initialize("third", hermes_home=tmp_path, agent_identity="third-profile")
    provider.sync_turn("user", "assistant")
    assert provider.prefetch("query") == ""
    assert "Unable to read ReMe provider config" in provider.unavailable_reason()
    assert provider._write_thread is None
    assert [path for path, _ in requests] == ["/health_check", "/next/health_check", "/next/search"]


def test_provider_failure_does_not_escape_model_path(monkeypatch, tmp_path, reme_http_server):
    endpoint, _ = reme_http_server
    monkeypatch.setattr(PLUGIN_MODULE, "load_config", lambda home: ReMeConfig(endpoint=endpoint))
    provider = ReMeMemoryProvider()
    provider.initialize("session", hermes_home=tmp_path)

    def fail(*args, **kwargs):
        raise ReMeServiceError("offline")

    monkeypatch.setattr(provider._client, "call", fail)
    assert provider.prefetch("query") == ""
    assert provider.recall_status() is None
    provider.shutdown()


def test_shutdown_drains_all_accepted_http_writes():
    entered = threading.Event()
    release = threading.Event()

    writes = []

    def record(action, payload):
        assert action == "auto_memory"
        writes.append(payload)
        if len(writes) == 1:
            entered.set()
            release.wait(timeout=2)

    provider = ReMeMemoryProvider()
    provider._client = types.SimpleNamespace(call=record)
    provider._healthy = True
    provider._config = ReMeConfig(shutdown_timeout=1)
    for index in range(3):
        provider.sync_turn(f"user {index}", f"assistant {index}", session_id=f"session-{index}")
    assert entered.wait(timeout=1)

    shutdown = threading.Thread(target=provider.shutdown)
    shutdown.start()
    deadline = time.monotonic() + 1
    while not provider._shutdown_started and time.monotonic() < deadline:
        time.sleep(0.001)
    assert provider._shutdown_started is True
    release.set()
    shutdown.join(timeout=2)

    assert shutdown.is_alive() is False
    assert len(writes) == 3
    assert provider.prefetch("query") == ""


def test_writer_inherits_hermes_profile_context():
    profile = contextvars.ContextVar("test_hermes_profile", default="default")

    profiles = []

    def record(*_args, **_kwargs):
        profiles.append(profile.get())

    provider = ReMeMemoryProvider()
    provider._client = types.SimpleNamespace(call=record)
    provider._healthy = True
    token = profile.set("work")
    try:
        provider.sync_turn("user", "assistant", session_id="session")
    finally:
        profile.reset(token)
    provider.shutdown()

    assert profiles == ["work"]


def test_recall_timeout_includes_waiting_for_background_write():
    write_entered = threading.Event()
    write_release = threading.Event()
    search_entered = threading.Event()

    def call(action, _payload, *, timeout=None):
        del timeout
        if action == "auto_memory":
            write_entered.set()
            write_release.wait(timeout=2)
        else:
            search_entered.set()
        return {"success": True, "answer": "remembered", "metadata": {}}

    provider = ReMeMemoryProvider()
    provider._client = types.SimpleNamespace(call=call)
    provider._healthy = True
    provider._config = ReMeConfig(recall_timeout=0.05)
    provider.sync_turn("user", "assistant", session_id="session")
    assert write_entered.wait(timeout=1)

    started = time.monotonic()
    assert provider.prefetch("query") == ""
    elapsed = time.monotonic() - started

    assert elapsed < 0.2
    assert search_entered.is_set() is False
    write_release.set()
    provider.shutdown()


def test_shutdown_timeout_drops_pending_writes_and_allows_reinitialize(tmp_path, reme_http_server):
    endpoint, requests = reme_http_server
    entered = threading.Event()
    release = threading.Event()
    writes = []

    def record(_action, payload):
        writes.append(payload)
        entered.set()
        release.wait(timeout=2)

    provider = ReMeMemoryProvider()
    provider._config = ReMeConfig(shutdown_timeout=0.02)
    provider._client = types.SimpleNamespace(call=record)
    provider._healthy = True
    provider.sync_turn("first", "", session_id="s")
    assert entered.wait(timeout=1)
    provider.sync_turn("pending", "", session_id="s")
    provider.shutdown()
    with pytest.raises(RuntimeError, match="writer is still running"):
        provider.initialize("second", hermes_home=tmp_path)
    release.set()
    provider._write_thread.join(timeout=2)
    assert not provider._write_thread.is_alive()

    path = config_path(tmp_path)
    path.parent.mkdir()
    path.write_text(json.dumps({"endpoint": endpoint}), encoding="utf-8")
    provider.initialize("second", hermes_home=tmp_path)
    provider.sync_turn("new", "", session_id="s2")
    provider.shutdown()
    assert len(writes) == 1
    assert [path for path, _ in requests] == ["/health_check", "/auto_memory"]
