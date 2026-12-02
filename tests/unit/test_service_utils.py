"""Tests for the psutil-based service discovery helpers in ``reme.reme``.

Covers the cross-platform replacements for the old ``lsof`` / ``pgrep``
shell-outs:

* ``_pid_on_port`` — real integration (open a listening socket, find its
  PID) plus a mock test proving inaccessible processes are skipped, not
  crashed on.
* ``_scan_reme_procs`` — mock ``psutil.process_iter`` to assert cmdline
  parsing, defaulting, filtering, and AccessDenied tolerance.
"""

# pylint: disable=protected-access,missing-function-docstring,unused-argument

import os
import json
import socket
from pathlib import Path
from types import SimpleNamespace

import httpx
import psutil
import pytest

from reme.constants import normalize_connect_host
from reme import reme as su

# ----------------------------------------------------------------------
# Fakes for mocking psutil.process_iter
# ----------------------------------------------------------------------


def _conn(port: int, status=psutil.CONN_LISTEN, has_laddr: bool = True):
    return SimpleNamespace(status=status, laddr=SimpleNamespace(port=port) if has_laddr else None)


class _FakeProc:
    """Stand-in for a psutil.Process yielded by process_iter."""

    def __init__(self, pid: int, *, cmdline=None, conns=None, conn_exc=None, cwd=None):
        self.info = {"pid": pid, "cmdline": cmdline if cmdline is not None else []}
        self._conns = conns or []
        self._conn_exc = conn_exc
        self._cwd = cwd

    def cwd(self):
        return str(self._cwd or Path.cwd())

    def net_connections(self, kind="tcp"):
        if self._conn_exc is not None:
            raise self._conn_exc
        return self._conns


class _RaisingInfoProc:
    """Process whose `.info` access raises (simulates AccessDenied in iteration)."""

    def __init__(self, exc):
        self._exc = exc

    @property
    def info(self):
        raise self._exc


def _patch_iter(monkeypatch, procs):
    monkeypatch.setattr(su.psutil, "process_iter", lambda attrs=None: iter(procs))


# ----------------------------------------------------------------------
# _pid_on_port
# ----------------------------------------------------------------------


def test_pid_on_port_finds_own_listening_socket():
    """Real integration: a listening socket is attributed to this process's PID."""
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    try:
        assert su._pid_on_port(port) == os.getpid()
    finally:
        srv.close()


def test_pid_on_port_none_when_nobody_listening():
    """A port with no listener resolves to None."""
    # Grab then immediately release an ephemeral port to get a number that is
    # (almost certainly) unbound right now.
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    free_port = s.getsockname()[1]
    s.close()
    assert su._pid_on_port(free_port) is None


def test_pid_on_port_skips_inaccessible_processes(monkeypatch):
    """AccessDenied on one process must not abort the scan of the rest."""
    procs = [
        _FakeProc(111, conn_exc=psutil.AccessDenied(pid=111)),
        _FakeProc(222, conn_exc=psutil.NoSuchProcess(pid=222)),
        _FakeProc(333, conns=[_conn(9999)]),
    ]
    _patch_iter(monkeypatch, procs)
    assert su._pid_on_port(9999) == 333


def test_pid_on_port_ignores_non_listen_and_mismatched(monkeypatch):
    """Only LISTEN sockets on the exact port match."""
    procs = [
        _FakeProc(1, conns=[_conn(9999, status=psutil.CONN_ESTABLISHED)]),  # right port, wrong state
        _FakeProc(2, conns=[_conn(8888)]),  # listening, wrong port
        _FakeProc(3, conns=[_conn(9999, has_laddr=False)]),  # no laddr
    ]
    _patch_iter(monkeypatch, procs)
    assert su._pid_on_port(9999) is None


# ----------------------------------------------------------------------
# _scan_reme_procs
# ----------------------------------------------------------------------


def test_scan_reme_procs_parses_host_and_port(monkeypatch):
    procs = [
        _FakeProc(
            123,
            cmdline=["python", "-m", "reme.reme", "start", "service.host=0.0.0.0", "service.port=8123"],
        ),
    ]
    _patch_iter(monkeypatch, procs)
    assert list(su._scan_reme_procs()) == [(123, "0.0.0.0", 8123)]


def test_scan_reme_procs_accepts_prefixed_cli_arguments(monkeypatch):
    procs = [
        _FakeProc(
            123,
            cmdline=["reme", "start", "--service.host=0.0.0.0", "-service.port=8123"],
        ),
    ]
    _patch_iter(monkeypatch, procs)
    assert list(su._scan_reme_procs()) == [(123, "0.0.0.0", 8123)]


def test_scan_reme_procs_defaults_when_args_absent(monkeypatch):
    procs = [_FakeProc(7, cmdline=["reme", "start"])]
    _patch_iter(monkeypatch, procs)
    assert list(su._scan_reme_procs()) == [(7, su.REME_DEFAULT_HOST, su.REME_DEFAULT_PORT)]


def test_scan_reme_procs_filters_unrelated(monkeypatch):
    procs = [
        _FakeProc(1, cmdline=["reme", "find_reme"]),  # no 'start' token
        _FakeProc(2, cmdline=["python", "-m", "http.server", "start"]),  # no reme token
        _FakeProc(3, cmdline=[]),  # empty cmdline
    ]
    _patch_iter(monkeypatch, procs)
    assert not list(su._scan_reme_procs())


def test_scan_reme_procs_ignores_non_digit_port(monkeypatch):
    """A malformed service.port= falls back to the default port, not a crash."""
    procs = [_FakeProc(9, cmdline=["reme", "start", "service.port=notaport"])]
    _patch_iter(monkeypatch, procs)
    assert list(su._scan_reme_procs()) == [(9, su.REME_DEFAULT_HOST, su.REME_DEFAULT_PORT)]


def test_scan_reme_procs_skips_access_denied(monkeypatch):
    """A process that denies cmdline access is skipped, others still scanned."""
    procs = [
        _RaisingInfoProc(psutil.AccessDenied(pid=99)),
        _FakeProc(5, cmdline=["reme", "start"]),
    ]
    _patch_iter(monkeypatch, procs)
    assert list(su._scan_reme_procs()) == [(5, su.REME_DEFAULT_HOST, su.REME_DEFAULT_PORT)]


def test_connect_host_converts_wildcard_bind_address():
    assert normalize_connect_host("0.0.0.0") == "127.0.0.1"
    assert normalize_connect_host("::") == "::1"
    assert normalize_connect_host("192.0.2.10") == "192.0.2.10"


@pytest.mark.asyncio
@pytest.mark.parametrize("challenge,expected", [('ReMe realm="ReMe"', "reme"), ('Basic realm="other"', "occupied")])
async def test_discovery_identifies_protected_service_without_credentials(monkeypatch, challenge, expected):
    monkeypatch.setenv("REME_API_TOKEN", "discovery-fixture")
    seen = []

    def health(request):
        seen.append(request.headers.get("X-ReMe-API-Token"))
        return httpx.Response(401, headers={"WWW-Authenticate": challenge})

    client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(health), **kw))
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        assert await su.find_reme("127.0.0.1", listener.getsockname()[1]) == expected
    assert seen == [None]


@pytest.mark.asyncio
async def test_find_reme_uses_ipv6_for_wildcard_listener_probe(monkeypatch):
    """IPv6 listener probes use IPv6 sockets and clients connect through loopback."""
    probed_hosts = []

    class FailedProbeClient:
        """Client probe that simulates no running service."""

        def __init__(self, *, host, **_kwargs):
            probed_hosts.append(host)

        async def __aenter__(self):
            raise OSError("no running service")

        async def __aexit__(self, *_args):
            return None

    socket_families = []

    class FakeSocket:
        """Socket probe that records the selected address family."""

        def __init__(self, family, _kind):
            socket_families.append(family)

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def setsockopt(self, *_args):
            return None

        def bind(self, address):
            assert address == ("::", 8123)

    monkeypatch.setattr("reme.components.client.http_client.HttpClient", FailedProbeClient)
    monkeypatch.setattr(su.socket, "socket", FakeSocket)

    assert await su.find_reme("::", 8123) == "free"
    assert probed_hosts == ["::1"]
    assert socket_families == [socket.AF_INET6]


@pytest.mark.asyncio
async def test_find_reme_detects_wildcard_conflict_on_another_local_address(monkeypatch):
    """Bind probing must preserve wildcard semantics when another local address owns the port."""
    probed_hosts = []

    class FailedProbeClient:
        """Client probe that simulates no running service."""

        def __init__(self, *, host, **_kwargs):
            probed_hosts.append(host)

        async def __aenter__(self):
            raise OSError("no running service")

        async def __aexit__(self, *_args):
            return None

    class ConflictingWildcardSocket:
        """Model Linux bind semantics when another local address owns the port."""

        def __init__(self, family, _kind):
            assert family == socket.AF_INET

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def setsockopt(self, *_args):
            return None

        def bind(self, address):
            assert address == ("0.0.0.0", 8123)
            raise OSError("address already in use by a listener on another local address")

    monkeypatch.setattr("reme.components.client.http_client.HttpClient", FailedProbeClient)
    monkeypatch.setattr(su.socket, "socket", ConflictingWildcardSocket)

    assert await su.find_reme("0.0.0.0", 8123) == "occupied"
    assert probed_hosts == ["127.0.0.1"]


def test_running_app_config_preserves_plugins(monkeypatch):
    """Process replay keeps the enabled plugins with the service settings."""
    _patch_iter(monkeypatch, [_FakeProc(1, cmdline=["reme", "start", "config=example"])])
    monkeypatch.setattr(
        su,
        "resolve_app_config",
        lambda **_kwargs: {
            "plugins": ["example"],
            "service": {"backend": "plugin-client", "port": 9911},
        },
    )

    assert su.running_app_config() == {
        "plugins": ["example"],
        "service": {"backend": "plugin-client", "port": 9911},
    }


def test_running_app_config_uses_current_worker_plugins(monkeypatch):
    parent = _FakeProc(10, cmdline=["reme", "start", 'plugins=["initial"]'])
    worker = _FakeProc(11, cmdline=["python", "-m", "reme.daemon.worker", "127.0.0.1", "8127", "current", "extra"])
    worker.info["ppid"] = 10
    _patch_iter(monkeypatch, [parent, worker])
    assert list(su._iter_running_configs()) == [
        (11, {"service": {"backend": "http", "host": "127.0.0.1", "port": 8127}, "plugins": ["current", "extra"]}),
    ]


def test_discovery_ignores_container_init_and_replays_real_cli(monkeypatch):
    """Tini's original argv omits environment overrides applied by the entrypoint."""
    procs = [
        _FakeProc(1, cmdline=["/usr/bin/tini", "--", "python", "/usr/local/lib/reme_container.py", "start"]),
        _FakeProc(2, cmdline=["/opt/venv/bin/python", "/opt/venv/bin/reme", "start", 'service={"port":8124}']),
    ]
    _patch_iter(monkeypatch, procs)
    assert su.running_app_config()["service"]["port"] == 8124
    assert list(su._scan_reme_procs()) == [(2, su.REME_DEFAULT_HOST, 8124)]


def test_discovery_resolves_mounted_config_port(tmp_path, monkeypatch):
    """find_reme follows ports from JSON configs as well as dot-notation overrides."""
    config = tmp_path / "reme.json"
    config.write_text(json.dumps({"service": {"backend": "http", "host": "0.0.0.0", "port": 8125}}))
    _patch_iter(monkeypatch, [_FakeProc(2, cmdline=["reme", "start", f"config={config}"])])
    assert list(su._scan_reme_procs()) == [(2, "0.0.0.0", 8125)]


def test_discovery_uses_server_cwd_for_relative_config(tmp_path, monkeypatch):
    server_cwd = tmp_path / "server"
    server_cwd.mkdir()
    (server_cwd / "reme.yaml").write_text("service: {backend: http, port: 8126}\nplugins: [example]\n")
    (tmp_path / "reme.yaml").write_text("service: {port: 9999}\n")
    monkeypatch.chdir(tmp_path)
    _patch_iter(monkeypatch, [_FakeProc(2, cmdline=["reme", "start", "config=reme.yaml"], cwd=server_cwd)])

    assert list(su._scan_reme_procs()) == [(2, su.REME_DEFAULT_HOST, 8126)]
    assert su.running_app_config() == {
        "service": {"backend": "http", "port": 8126},
        "plugins": ["example"],
    }


@pytest.mark.parametrize("name", ["default", "external.yaml"])
def test_discovery_resolves_named_configs_without_process_cwd(name, tmp_path, monkeypatch):
    if name == "external.yaml":
        path = tmp_path / "external-config.yaml"
        path.write_text("service: {backend: http}\n")
        entry = SimpleNamespace(name=name, group="reme.configs", load=lambda: path)
        monkeypatch.setattr(
            "reme.config.config_parser.find_entry_points",
            lambda group, requested: [entry] if group == entry.group and requested == name else [],
        )

    proc = _FakeProc(2, cmdline=["reme", "start", f"config={name}"])

    def denied():
        raise psutil.AccessDenied(pid=2)

    monkeypatch.setattr(proc, "cwd", denied)
    _patch_iter(monkeypatch, [proc])

    assert su.running_app_config()["service"]["backend"] == "http"
    assert list(su._scan_reme_procs()) == [(2, su.REME_DEFAULT_HOST, su.REME_DEFAULT_PORT)]


def test_discovery_keeps_overrides_when_running_config_is_missing(tmp_path, monkeypatch):
    server_cwd = tmp_path / "server"
    server_cwd.mkdir()
    (tmp_path / "reme.yaml").write_text("service: {backend: mcp, port: 9999}\n")
    monkeypatch.chdir(tmp_path)
    _patch_iter(
        monkeypatch,
        [_FakeProc(2, cmdline=["reme", "start", "config=reme.yaml", "service.port=8127"], cwd=server_cwd)],
    )

    assert list(su._scan_reme_procs()) == [(2, su.REME_DEFAULT_HOST, 8127)]
    assert su.running_app_config() is None


def test_discovery_skips_local_jobs_and_unreadable_configs_without_service_settings(tmp_path, monkeypatch):
    procs = [
        _FakeProc(1, cmdline=["reme", "start", "job=auto_dream", "service.port=8181"]),
        _FakeProc(2, cmdline=["reme", "start", "config=missing.yaml"], cwd=tmp_path),
        _FakeProc(3, cmdline=["reme", "start", "service.backend=cli", "service.job=auto_dream"]),
        _FakeProc(4, cmdline=["reme", "start", "service.backend=http", "service.port=8184"]),
    ]
    _patch_iter(monkeypatch, procs)

    assert su.running_app_config()["service"]["port"] == 8184
    assert list(su._scan_reme_procs()) == [(4, su.REME_DEFAULT_HOST, 8184)]


@pytest.mark.parametrize(
    "command",
    [
        ["reme", "--start"],
        ["python3.11", "-u", "-m", "reme.reme", "-start"],
        ["/opt/venv/bin/python", "/opt/venv/bin/reme", "start"],
        ["C:\\Python\\python.exe", "C:\\Python\\Scripts\\reme.exe", "start"],
    ],
)
def test_discovery_accepts_cli_launchers_and_action_prefixes(command, monkeypatch):
    _patch_iter(monkeypatch, [_FakeProc(7, cmdline=command)])
    assert su._start_arguments(command) == []
    assert list(su._scan_reme_procs()) == [(7, su.REME_DEFAULT_HOST, su.REME_DEFAULT_PORT)]


@pytest.mark.parametrize(
    "command",
    [
        ["tini", "--", "reme", "start"],
        ["dumb-init", "reme", "start"],
        ["python", "/usr/local/lib/reme_container.py", "start"],
        ["python", "-c", "reme.py", "start"],
        ["other-reme-app", "start"],
    ],
)
def test_discovery_filters_supervisors_and_unrelated_commands(command, monkeypatch):
    _patch_iter(monkeypatch, [_FakeProc(7, cmdline=command)])
    assert su.running_app_config() is None
    assert not list(su._scan_reme_procs())
