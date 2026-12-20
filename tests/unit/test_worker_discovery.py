"""A worker hint can accelerate explicit CLI routing but never supply launch options."""

import os
import subprocess
import sys
from unittest.mock import Mock

import pytest

from reme.daemon import discovery


@pytest.mark.skipif(os.name != "posix", reason="PID hints require per-user POSIX permissions")
def test_worker_record_validation(tmp_path, monkeypatch):
    monkeypatch.setattr("tempfile.gettempdir", lambda: str(tmp_path))
    port = 34567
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
        "alias=job",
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
        assert lookup() == {
            "plugins": ["example"],
            "service": {
                "backend": "http",
                "host": "0.0.0.0",
                "port": port,
                "cli_aliases": {"alias": "job"},
                "mcp_path": "/tools",
            },
        }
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
