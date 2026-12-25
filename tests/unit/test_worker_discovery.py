"""A worker hint can accelerate explicit CLI routing but never supply launch options."""

import os
import subprocess
import sys
from contextlib import nullcontext
from unittest.mock import AsyncMock, Mock

import pytest

from reme.daemon import discovery
from reme.services.cli import remote, start


@pytest.mark.skipif(os.name != "posix", reason="PID hints require per-user POSIX permissions")
@pytest.mark.parametrize("port", [discovery.REME_DEFAULT_PORT, 34567])
def test_worker_record_validation(tmp_path, monkeypatch, port):
    monkeypatch.setattr("tempfile.gettempdir", lambda: str(tmp_path))
    process = Mock()
    process.create_time.return_value = 123.0
    process.uids.return_value.effective = os.geteuid()
    process.cmdline.return_value = [
        "python",
        "-m",
        "reme.daemon.worker",
        "0.0.0.0",
        str(port),
        "example",
        "--mcp-path=/tools",
    ]
    monkeypatch.setattr(discovery.psutil, "Process", lambda *args: process)
    fallback = {"service": {"host": "127.0.0.1", "port": port}}
    scan = Mock(side_effect=lambda: iter([(1, fallback)]))
    monkeypatch.setattr(discovery, "_iter_running_configs", scan)

    def lookup():
        return discovery.running_app_config(host="127.0.0.1", port=port)

    assert lookup() is fallback
    assert not list(tmp_path.iterdir())
    scan.reset_mock()
    with discovery.worker_record(port):
        path = discovery._worker_record(port)
        assert path.read_text().split() == [str(os.getpid()), "123.0"]
        expected = {
            "plugins": ["example"],
            "service": {
                "backend": "http",
                "host": "0.0.0.0",
                "port": port,
                "mcp_path": "/tools",
            },
        }
        assert lookup() == expected
        if port == discovery.REME_DEFAULT_PORT:
            assert discovery.running_app_config() == expected
        scan.assert_not_called()
        assert discovery.running_app_config(host="::1", port=port) is None
        process.create_time.return_value = 456.0
        assert lookup() is fallback
        process.create_time.return_value = 123.0
        process.uids.return_value.effective += 1
        assert lookup() is fallback
        process.uids.return_value.effective -= 1
        process.cmdline.return_value[2] = "another.worker"
        assert lookup() is fallback
        assert discovery.running_app_config() is fallback
    assert not path.exists()
    with discovery.worker_record(port):
        path.unlink()
        os.mkfifo(path)
        assert lookup() is fallback
    assert path.is_fifo()
    path.unlink()
    path.write_bytes(b"invalid")
    assert lookup() is fallback


@pytest.mark.parametrize(
    "info",
    ["broken", "{}", '{"host":"localhost"}', '{"host":"localhost","port":true}', '{"host":"","port":1234}'],
)
def test_invalid_service_info_never_selects_another_endpoint(monkeypatch, info):
    from reme.components.client import HttpClient, MCPClient

    monkeypatch.setenv("REME_SERVICE_INFO", info)
    for client in (HttpClient, MCPClient):
        with pytest.raises(ValueError, match="REME_SERVICE_INFO") as error:
            client()
        assert info not in str(error.value)
    assert HttpClient(host="localhost", port=1234).base_url == "http://localhost:1234"


@pytest.mark.parametrize("options", [{"host": ""}, {"port": 0}, {"port": 65536}, {"port": True}])
def test_clients_reject_invalid_explicit_service_coordinates(monkeypatch, options):
    from reme.components.client import HttpClient, MCPClient

    monkeypatch.setenv("REME_SERVICE_INFO", '{"host":"localhost","port":34567}')
    for client in (HttpClient, MCPClient):
        with pytest.raises(ValueError):
            client(**options)


@pytest.mark.parametrize("port", [True, -1, 65536])
def test_loopback_rejects_invalid_ports_before_connecting(monkeypatch, port):
    config = discovery._worker_config("127.0.0.1", 2333, [])
    monkeypatch.setattr(remote, "running_app_config", Mock(return_value=config))
    connection = Mock(side_effect=AssertionError("unexpected connection"))
    monkeypatch.setattr("reme.components.client.loopback.HTTPConnection", connection)
    with pytest.raises(SystemExit, match="port"):
        remote.call_server("version", port=port)
    connection.assert_not_called()


def test_clients_resolve_only_missing_service_coordinates(monkeypatch):
    from reme.components.client import HttpClient, MCPClient

    monkeypatch.setenv("REME_SERVICE_INFO", '{"host":"::","port":34567}')
    assert HttpClient(port=1234).base_url == "http://[::1]:1234"
    client = MCPClient(host="localhost")
    assert (client.host, client.port) == ("localhost", 34567)


@pytest.mark.parametrize("target", [{}, {"host": "localhost", "port": 34567}])
def test_cli_without_process_listing(monkeypatch, target):
    """A restricted client can still call its configured HTTP endpoint."""
    monkeypatch.delenv("REME_SERVICE_INFO", raising=False)
    monkeypatch.setattr(discovery, "_recorded_worker", lambda host, port: None)
    monkeypatch.setattr(discovery.psutil, "process_iter", Mock(side_effect=PermissionError("sandbox")))
    send = AsyncMock()
    monkeypatch.setattr(remote, "_send_request", send)

    remote.call_server("version", **target)

    send.assert_awaited_once()
    client_cls, options, backend, job, *_ = send.await_args.args
    assert backend == "http"
    assert job == "version"
    host = target.get("host", discovery.REME_DEFAULT_HOST)
    port = target.get("port", discovery.REME_DEFAULT_PORT)
    assert client_cls(**options).base_url == f"http://{host}:{port}"


@pytest.mark.parametrize("backend", ["http", "mcp"])
def test_cli_resolves_configured_port_without_overwriting_published_host(tmp_path, monkeypatch, backend):
    config = tmp_path / "listener.yaml"
    config.write_text('extends: file_system\nservice: {port: "29001"}\n')
    monkeypatch.setenv("REME_SERVICE_INFO", '{"host":"localhost","port":34567}')
    monkeypatch.setattr(remote, "running_app_config", Mock(return_value=None))
    send = AsyncMock()
    monkeypatch.setattr(remote, "_send_request", send)

    remote.call_server("version", config=str(config), backend=backend)

    client_cls, options, *_ = send.await_args.args
    assert options == {"port": 29001}
    client = client_cls(**options)
    if backend == "mcp":
        assert (client.host, client.port) == ("localhost", 29001)
    else:
        assert client.base_url == "http://localhost:29001"


@pytest.mark.asyncio
async def test_discovery_skips_invalid_listeners_and_only_probes_explicit_partial_addresses(monkeypatch, tmp_path):
    missing = f"config={tmp_path / 'missing.yaml'}"
    processes = [
        Mock(info={"pid": 1, "ppid": 0, "cmdline": ["python", "-m", "reme.daemon.worker", "localhost", "65536"]}),
        Mock(info={"pid": 2, "cmdline": ["reme", "start", "service.port=broken"]}),
        Mock(info={"pid": 3, "cmdline": ["reme", "start", missing, "service.backend=http"]}),
        Mock(info={"pid": 4, "cmdline": ["reme", "start", missing, "service.port=28990"]}),
        Mock(info={"pid": 5, "cmdline": ["reme", "start", "service.host=::", 'service.port="34567"']}),
    ]
    monkeypatch.setattr(discovery, "_processes", lambda attrs: iter(processes))
    monkeypatch.setattr(discovery, "_recorded_worker", lambda host, port: None)
    service = discovery.running_app_config()["service"]
    assert (service["host"], service["port"]) == ("::", 34567)
    probe = AsyncMock(side_effect=["free", "free", "reme"])
    monkeypatch.setattr(discovery, "find_reme", probe)
    assert await discovery.locate_reme() == ("::1", 34567, 5)
    assert [call.args for call in probe.await_args_list] == [
        (discovery.REME_DEFAULT_HOST, discovery.REME_DEFAULT_PORT),
        (discovery.REME_DEFAULT_HOST, 28990),
        ("::", 34567),
    ]


def test_find_reme_without_process_listing(monkeypatch, capsys):
    """A successful health probe is enough when the PID is unavailable."""
    monkeypatch.setattr(discovery.psutil, "process_iter", Mock(side_effect=PermissionError("sandbox")))
    probe = AsyncMock(return_value="reme")
    monkeypatch.setattr(discovery, "find_reme", probe)
    start.cli_find_reme()
    assert (
        capsys.readouterr().out.strip()
        == f"HOST={discovery.REME_DEFAULT_HOST} PORT={discovery.REME_DEFAULT_PORT} PID=unknown"
    )

    probe.return_value = "free"
    with pytest.raises(SystemExit, match="1"):
        start.cli_find_reme()
    assert "reme start config=file_system" in capsys.readouterr().err


def test_loopback_import_and_registration():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from unittest.mock import Mock
from reme.components.client.loopback import local_response
from reme.services.cli import remote
service = {"backend": "http", "host": "127.0.0.1", "port": 2333}
remote.running_app_config = Mock(return_value={"service": service, "plugins": ["server-only"]})
remote._local_http = Mock()
remote.call_server("list_context", type="plugin", cli_json=True)
remote._local_http.assert_called_once_with(
    "127.0.0.1", {"host": "127.0.0.1", "port": 2333}, "list_context", {"type": "plugin"}, True
)
assert "reme.plugin" not in sys.modules
assert "httpx" not in sys.modules
assert "pydantic" not in sys.modules
assert "reme.core.builtins" not in sys.modules
assert "reme.components.client.mcp" not in sys.modules
assert "reme.components.client.http" not in sys.modules
from reme.core.registry import R
from reme.enumeration import ComponentEnum
assert R.get(ComponentEnum.CLIENT, "http").__name__ == "HttpClient"
assert R.get(ComponentEnum.CLIENT, "mcp").__name__ == "MCPClient"
""",
        ],
        check=True,
        timeout=60,
    )


@pytest.mark.parametrize("job,field", [("shell", "cmd"), ("python", "code")])
def test_local_http_uses_worker_plugins_and_forwards_stdin(monkeypatch, job, field):
    import io

    config = discovery._worker_config("0.0.0.0", 34567, ["server-only"])
    monkeypatch.setattr(remote, "running_app_config", Mock(return_value=config))
    monkeypatch.setattr(sys, "stdin", io.StringIO("input\n"))
    send = Mock()
    monkeypatch.setattr(remote, "_local_http", send)

    remote.call_server(job, port=34567, timeout=3, show_metadata=True)

    options = {"host": "0.0.0.0", "port": 34567, "timeout": 3, "show_metadata": True}
    send.assert_called_once_with("127.0.0.1", options, job, {field: "input\n"}, False)


@pytest.mark.parametrize(
    "job,options",
    [
        ("list", {}),
        ("upload", {}),
        ("download", {}),
        ("version", {"backend": "mcp"}),
        ("download", {"backend": "mcp"}),
        ("version", {"host": "example.org"}),
        ("bad/path", {}),
    ],
)
def test_builtin_clients_do_not_load_worker_plugins(monkeypatch, job, options):
    from reme.core.registry import R
    from reme.enumeration import ComponentEnum

    config = discovery._worker_config("127.0.0.1", 2333, ["server-only", "--mcp-path=/tools"])
    monkeypatch.setattr(remote, "running_app_config", Mock(return_value=config))
    send = AsyncMock()
    monkeypatch.setattr(remote, "_send_request", send)
    remote.call_server(job, **options)
    client, settings, backend, action, *_ = send.await_args.args
    expected = "http" if job == "download" else options.get("backend", "http")
    assert (backend, action) == (expected, job)
    assert client is R.get(ComponentEnum.CLIENT, expected)
    assert settings.get("mcp_path") == ("/tools" if backend == "mcp" else None)


def test_custom_client_uses_plugin_registry(monkeypatch):
    config = discovery._worker_config("127.0.0.1", 2333, ["example"])
    monkeypatch.setattr(remote, "running_app_config", Mock(return_value=config))
    runtime = Mock(config=config)
    resolve = Mock(return_value=runtime)
    monkeypatch.setattr("reme.plugin.resolve_plugin_runtime", resolve)
    send = AsyncMock()
    monkeypatch.setattr(remote, "_send_request", send)

    remote.call_server("version", backend="custom")

    resolve.assert_called_once_with(config)
    client, _, backend, action, *_ = send.await_args.args
    assert client is runtime.registry.get.return_value
    assert (backend, action) == ("custom", "version")


def test_local_http_accepts_restart_receipt_without_replaying(monkeypatch, capsys):
    from reme.components.client import loopback

    config = discovery._worker_config("127.0.0.1", 2333, ["server-only"])
    monkeypatch.setattr(remote, "running_app_config", Mock(return_value=config))
    connection = Mock()
    monkeypatch.setattr(loopback, "HTTPConnection", Mock(return_value=connection))
    response = Mock(status=202)
    connection.getresponse.return_value = nullcontext(response)
    response.read.return_value = b'{"success":true,"answer":"accepted","metadata":{}}'

    remote.call_server("restart_service", cli_args={}, env={})

    assert capsys.readouterr().out == "accepted\n"
    connection.request.assert_called_once()
    connection.close.assert_called_once()


@pytest.mark.parametrize(
    "body",
    [b'{"answer":"ok","metadata":{}}', b'{"answer":"ok","success":1,"metadata":{}}', b'{"answer":"ok","success":true}'],
)
def test_local_http_rejects_incomplete_job_responses(monkeypatch, capsys, body):
    from reme.components.client import loopback

    response = Mock()
    response.read.return_value = body
    monkeypatch.setattr(loopback, "local_response", lambda *args: nullcontext(response))
    with pytest.raises(SystemExit, match="Invalid Job response"):
        remote._local_http("localhost", {"port": 2333}, "version", {}, False)
    assert not capsys.readouterr().out


def test_client_does_not_accept_listener_overrides(monkeypatch):
    lookup = Mock()
    monkeypatch.setattr(remote, "running_app_config", lookup)
    with pytest.raises(ValueError, match="host and port"):
        remote.call_server("version", service={"port": 2333})
    lookup.assert_not_called()


@pytest.mark.parametrize(("stdin", "expected"), [("", {}), ("echo piped\n", {"cmd": "echo piped\n"})])
def test_remote_cli_leaves_missing_arguments_to_job(monkeypatch, stdin, expected):
    import io

    monkeypatch.setattr(sys, "stdin", io.StringIO(stdin))
    monkeypatch.setattr(remote, "running_app_config", lambda **kwargs: None)
    send = AsyncMock()
    monkeypatch.setattr(remote, "_send_request", send)
    remote.call_server("shell")
    assert send.await_args.args[4] == expected


def test_local_cli_applies_defaults_with_empty_stdin(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "reme.reme",
            "start",
            "config=file_system",
            "job=shell",
            f"workspace_dir={tmp_path}",
            "log_to_file=false",
            "jobs.shell.defaults.cmd=echo configured",
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    assert result.stdout == "configured\n"


@pytest.mark.parametrize("worker", [True, False])
@pytest.mark.parametrize("job", ["version", "list"])
@pytest.mark.parametrize(
    "options",
    [
        {"transport": "sse"},
        {"mcp_path": "/tools"},
        {"backend": "mcp", "command": "python"},
        {"backend": "mcp", "transport": "stdio", "host": "localhost"},
        {"backend": "mcp", "transport": "sse"},
    ],
)
def test_cli_rejects_mismatched_client_options_before_dispatch(monkeypatch, worker, job, options):
    config = {"service": {"backend": "http", "host": "127.0.0.1", "port": 2333}}
    monkeypatch.setattr(remote, "running_app_config", Mock(return_value=config if worker else None))
    monkeypatch.setattr(remote, "connection_config", Mock(return_value=config))
    with pytest.raises(ValueError, match="client options|MCP transport"):
        remote.call_server(job, **options)
