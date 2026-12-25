"""Runtime version reporting and release checks."""

import os
import stat

import pytest

from reme import __version__
from reme.services import banner, create_service
from scripts.bump_version import bump_version, check_version


@pytest.mark.parametrize("backend", ["http", "mcp"])
@pytest.mark.parametrize(("host", "target"), [("::", "[::1]"), ("::1", "[::1]"), ("0.0.0.0", "127.0.0.1")])
def test_banner_reports_running_service(make_app, monkeypatch, capsys, backend, host, target):
    from reme.components.client import HttpClient, MCPClient

    monkeypatch.setattr(banner, "get_version", lambda name: "stale")
    monkeypatch.setenv("COLUMNS", "120")
    listener = {"host": host, "port": 3456}
    create_service(make_app(service={"backend": backend, **listener, "mcp_path": "/tools"}))
    output = capsys.readouterr().out
    url = f"http://{target}:3456"
    assert HttpClient(**listener).base_url == url
    assert str(MCPClient(**listener, mcp_path="/tools").build_transport().url) == f"{url}/tools"
    assert __version__ in output and f"{url}/tools" in output


def test_banner_omits_disabled_mcp(make_app, capsys):
    create_service(make_app(service={"backend": "http", "mcp_enabled": False}))
    output = capsys.readouterr().out
    assert "FastAPI" in output and "MCP" not in output


def test_stdio_reserves_stdout_for_mcp(make_app, capsys):
    create_service(make_app(service={"backend": "mcp", "transport": "stdio"}))
    assert not capsys.readouterr().out


def test_update_and_check_release_tag(tmp_path):
    path = tmp_path / "_version.py"
    path.write_text('# untouched\n__version__ = "1.2.3"\n')
    mode = stat.S_IMODE(path.stat().st_mode)
    assert bump_version(path, "1.2.4") == "1.2.3"
    assert check_version(path, "v1.2.4") == "1.2.4"
    assert stat.S_IMODE(path.stat().st_mode) == mode
    with pytest.raises(ValueError, match="release expects"):
        check_version(path, "1.2.3")
    assert path.read_text() == '# untouched\n__version__ = "1.2.4"\n'


def test_bad_versions_and_failed_replace_leave_source_intact(tmp_path, monkeypatch):
    path = tmp_path / "_version.py"
    source = '__version__ = "1.2.3"\n'
    path.write_text(source * 2)
    with pytest.raises(ValueError, match="exactly one"):
        bump_version(path, "1.2.4")
    assert path.read_text() == source * 2
    path.write_text(source)
    for version in ("1.2", "01.1.0", "v1.2.3", "1.2.3rc1"):
        with pytest.raises(ValueError, match="X.Y.Z"):
            bump_version(path, version)

    def fail(*args):
        raise OSError("cannot replace")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="cannot replace"):
        bump_version(path, "1.2.4")
    assert path.read_text() == source
    assert list(tmp_path.iterdir()) == [path]
