"""A worker hint can accelerate explicit CLI routing but never supply launch options."""

import os
import subprocess
import sys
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
from reme.components.client.loopback import local_response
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
