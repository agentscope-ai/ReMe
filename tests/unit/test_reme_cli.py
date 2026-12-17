"""Tests for the ReMe CLI entry helpers."""

import asyncio
import io
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from reme import reme as reme_module
from reme import Application, __version__
from reme.services.cli import remote, start, stdin
from reme.services.cli.local import run_local
from reme.config import start as cli_start
from reme.core.component import ComponentMixin
from reme.core.registry import create_application_registry
from reme.daemon import discovery
from reme.enumeration import ComponentEnum
from reme.plugin import Backend, Plugin, PluginManager, PluginRuntime


def _recording_client(seen, output="ok", base=object):
    """Build an async client stub that records construction and calls."""

    class RecordingClient(base):
        """Async client stub backed by a shared call record."""

        def __init__(self, **kwargs):
            seen["client_kwargs"] = kwargs

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_val, exc_tb):
            return None

        async def __call__(self, action: str, **kwargs):
            async for chunk in self.call_job(action, kwargs):
                yield chunk

        async def call_job(self, job_name: str, payload: dict):
            """Record route and payload separately, including action-bearing jobs."""
            seen["action"] = job_name
            seen["payload"] = payload
            yield output

    return RecordingClient


def _set_client_backend(monkeypatch, client_cls):
    monkeypatch.setattr(
        remote,
        "resolve_plugin_runtime",
        lambda config: PluginRuntime(
            config=dict(config),
            registry=SimpleNamespace(get=lambda component_type, backend: client_cls),
        ),
    )


def test_package_import_does_not_load_optional_core_dependencies():
    """The base package leaves optional core dependencies unloaded."""
    script = """
import importlib.abc


class BlockOptionalCoreDependencies(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        blocked = (
            "claude_agent_sdk",
            "dingtalk_stream",
            "openai_codex",
            "faiss",
            "jieba",
            "rjieba",
            "neo4j",
            "networkx",
            "pypdf",
            "polars",
            "tushare",
        )
        if any(fullname == name or fullname.startswith(f"{name}.") for name in blocked):
            raise AssertionError(f"eagerly imported optional core dependency: {fullname}")
        return None


import sys

sys.meta_path.insert(0, BlockOptionalCoreDependencies())
import reme
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr


def test_main_loads_env_before_calling_server(monkeypatch):
    """Client actions can resolve connection settings from the local .env."""
    events = []

    main_globals = reme_module.main.__globals__
    monkeypatch.setattr("sys.argv", ["reme", "shell", "cmd=pwd"])
    monkeypatch.setitem(main_globals, "load_env", lambda: events.append("load_env"))

    async def fake_call_server(action, **kwargs):
        events.append(("call_server", action, kwargs))

    monkeypatch.setattr(remote, "call_server", fake_call_server)

    reme_module.main()

    assert events == ["load_env", ("call_server", "shell", {"cmd": "pwd"})]


def test_main_saves_loaded_environment_in_start_config(monkeypatch, tmp_path):
    """The local application receives public environment values exactly once."""
    observed = {}

    async def record(app, name, arguments):
        observed.update(environment=app.config.environment, name=name, arguments=arguments)
        assert not hasattr(app.context, "service")

    monkeypatch.setattr(sys, "argv", ["reme", "start", "job=search", f"workspace_dir={tmp_path}", "query=hello"])
    monkeypatch.setattr(reme_module, "load_env", lambda: {"TOOL_ENV": "configured", "REME_API_TOKEN": "private"})
    monkeypatch.setattr(start, "run_local", record)
    monkeypatch.setattr(start, "precheck_start", lambda _: pytest.fail("Local invocation probed a port"))
    reme_module.main()
    assert observed == {"environment": {"TOOL_ENV": "configured"}, "name": "search", "arguments": {"query": "hello"}}


def test_local_job_config_separates_arguments(tmp_path):
    name, arguments, config = cli_start.local_job_config(
        {"config": "default", "workspace_dir": str(tmp_path), "job": "search", "query": "hello", "limit": 3}
    )
    assert name == "search" and arguments == {"query": "hello", "limit": 3}
    assert config["workspace_dir"] == str(tmp_path)
    assert config["enable_logo"] is config["log_to_console"] is False
    assert config["service"]["backend"] == "http"
    assert not {"job", "job_args"}.intersection(config["service"])


def test_port_precheck_skips_stdio():
    assert not discovery.should_precheck_start({"backend": "mcp", "transport": "stdio"})
    assert discovery.should_precheck_start({"backend": "http"})


def _local_app(tmp_path, **options):
    return Application(
        workspace_dir=str(tmp_path),
        log_to_console=False,
        log_to_file=False,
        service=options,
        jobs={
            "private": {"backend": "base", "enable_serve": False, "steps": [{"backend": "version_step"}]},
            "help": {"backend": "base", "steps": [{"backend": "help_step"}]},
            "fail": {"backend": "base", "steps": [{"backend": "web_search_step"}]},
        },
    )


@pytest.mark.asyncio
async def test_run_local_executes_private_job_and_closes_app(tmp_path, capsys):
    app = _local_app(tmp_path)
    await run_local(app, "private", {})
    assert not app.is_started
    assert capsys.readouterr().out == f"{__version__}\n"


@pytest.mark.asyncio
async def test_run_local_shows_metadata(tmp_path, capsys):
    app = _local_app(tmp_path, show_metadata=True)
    await run_local(app, "help", {})
    assert capsys.readouterr().out.splitlines()[-1] == '{"job_count": 2}'


@pytest.mark.asyncio
async def test_run_local_exits_nonzero_and_closes_on_failure(tmp_path, capsys):
    app = _local_app(tmp_path)
    with pytest.raises(SystemExit) as error:
        await run_local(app, "fail", {})
    assert error.value.code == 1
    assert not app.is_started
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "query is required\n"


def test_call_server_passes_client_kwargs_to_client(monkeypatch, capsys):
    """CLI helper forwards connection options to the selected client."""
    seen = {}
    _set_client_backend(monkeypatch, _recording_client(seen))
    monkeypatch.setattr(remote, "running_app_config", lambda **_: None)

    async def run():
        await remote.call_server(
            "search",
            backend="http",
            host="127.0.0.2",
            port=2444,
            timeout=1.5,
            query="hello",
        )

    asyncio.run(run())

    assert seen["client_kwargs"] == {"host": "127.0.0.2", "port": 2444, "timeout": 1.5}
    assert seen["action"] == "search"
    assert seen["payload"] == {"query": "hello"}
    assert capsys.readouterr().out == "ok\n"


def test_cli_preserves_job_action_argument(monkeypatch, capsys):
    """The Notebook job name and its action can coexist in one CLI invocation."""
    seen = {}
    _set_client_backend(monkeypatch, _recording_client(seen))
    monkeypatch.setattr(remote, "running_app_config", lambda: None)
    monkeypatch.setattr(reme_module, "load_env", lambda: {})
    monkeypatch.setattr(
        sys,
        "argv",
        ["reme", "manage_notebook", "kind=todo", "action=create", "project=ReMe", "text=记录事项"],
    )
    reme_module.main()
    assert seen["action"] == "manage_notebook"
    assert seen["payload"] == {"kind": "todo", "action": "create", "project": "ReMe", "text": "记录事项"}
    assert capsys.readouterr().out == "ok\n"


def test_call_server_treats_show_metadata_as_client_kwarg(monkeypatch, capsys):
    """show_metadata controls client display and is not sent as a tool argument."""
    seen = {}
    _set_client_backend(monkeypatch, _recording_client(seen))
    monkeypatch.setattr(remote, "running_app_config", lambda: None)

    async def run():
        await remote.call_server("version", backend="http", show_metadata=True)

    asyncio.run(run())

    assert seen["client_kwargs"] == {"host": "127.0.0.1", "port": 2333, "show_metadata": True}
    assert seen["action"] == "version"
    assert seen["payload"] == {}
    assert capsys.readouterr().out == "ok\n"


def test_call_server_passes_shell_parameters_as_payload(monkeypatch, capsys):
    """Shell-specific parameter names do not collide with client options."""
    seen = {}
    _set_client_backend(monkeypatch, _recording_client(seen))
    monkeypatch.setattr(remote, "running_app_config", lambda: None)

    async def run():
        await remote.call_server("shell", backend="http", cmd="ls", execution_timeout=5)

    asyncio.run(run())

    assert seen["action"] == "shell"
    assert seen["payload"] == {"cmd": "ls", "execution_timeout": 5}
    assert capsys.readouterr().out == "ok\n"


def test_call_server_passes_reme_python_parameters_as_payload(monkeypatch, capsys):
    """python's timeout parameter avoids the client-side timeout option."""
    seen = {}
    _set_client_backend(monkeypatch, _recording_client(seen))
    monkeypatch.setattr(remote, "running_app_config", lambda: None)

    async def run():
        await remote.call_server(
            "python",
            backend="http",
            code="print(1)",
            execution_timeout=5,
            timeout=1.5,
        )

    asyncio.run(run())

    assert seen["action"] == "python"
    assert seen["payload"] == {"code": "print(1)", "execution_timeout": 5}
    assert seen["client_kwargs"] == {"host": "127.0.0.1", "port": 2333, "timeout": 1.5}
    assert capsys.readouterr().out == "ok\n"


@pytest.mark.parametrize("backend", ["http", "mcp"])
@pytest.mark.parametrize(
    "action, job, field, options, body",
    [
        ("shell", "shell", "cmd", {}, 'x=inner\necho "$x" | head -1\n'),
        ("py", "python", "code", {"execution_timeout": 5}, 'for i in range(2):\n    print("中文", i)\n'),
        ("write", "write", "content", {"path": "remefs://daily/a", "mode": "append"}, '  {"a":true}\r\n\r\n'),
        ("apply_patch", "apply_patch", "patch", {}, "*** Begin Patch\n*** Add File: daily/a\n+$x\n*** End Patch\n"),
    ],
)
def test_cli_stdin_uses_resolved_job_and_preserves_text(monkeypatch, backend, action, job, field, options, body):
    seen = {}
    _set_client_backend(monkeypatch, _recording_client(seen))
    monkeypatch.setattr(remote, "running_app_config", lambda: {"service": {"cli_aliases": {"py": "python"}}})
    # The CLI must finish reading before asyncio.run takes over Ctrl+C handling.
    with io.TextIOWrapper(io.BytesIO(body.encode()), encoding="ascii") as source:
        monkeypatch.setattr(sys, "stdin", source)
        request = remote.call_server(action, backend=backend, timeout=20, **options)
    asyncio.run(request)
    assert seen["action"] == job
    assert seen["payload"] == {**options, field: body}
    assert seen["client_kwargs"]["timeout"] == 20


def test_cli_never_probes_stdin_for_explicit_arguments_or_unrelated_jobs(monkeypatch):
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: pytest.fail("unexpected stdin probe")))
    for name, arguments in (
        ("shell", {"cmd": ""}),
        ("python", {"code": None}),
        ("write", {"path": "remefs://daily/a", "content": ""}),
        ("apply_patch", {"patch": "patch"}),
        ("search", {"tags": ["demo"]}),
        ("edit", {"old": "a", "new": ""}),
        ("custom", {}),
    ):
        assert stdin.fill_stdin(name, arguments) == arguments
    for args in ({}, {"path": ""}, {"path": " "}, {"path": None}, {"path": 123}):
        with pytest.raises(SystemExit, match="path="):
            stdin.fill_stdin("write", args)


@pytest.mark.parametrize(
    "source, message",
    [
        (None, "cmd="),
        (SimpleNamespace(isatty=lambda: True), "cmd="),
        (io.BytesIO(), "empty stdin"),
        (io.BytesIO(b"\xff"), "UTF-8"),
        (io.BytesIO(b"secret"), "exceeds"),
    ],
)
def test_cli_stdin_failure_precedes_client_construction(monkeypatch, source, message):
    seen = {}
    _set_client_backend(monkeypatch, _recording_client(seen))
    monkeypatch.setattr(remote, "running_app_config", lambda: {})
    monkeypatch.setattr(stdin, "_MAX_STDIN_BYTES", 5)
    monkeypatch.setattr(sys, "stdin", source)
    with pytest.raises(SystemExit, match=message) as error:
        asyncio.run(remote.call_server("shell"))
    assert not seen and "secret" not in str(error.value)


def test_cli_write_does_not_replace_a_file_with_empty_or_partial_input(monkeypatch):
    class BrokenPipe(io.BytesIO):
        def read(self, size):
            if self.tell():
                raise OSError("read failed")
            return super().read(size)

    seen = {}
    _set_client_backend(monkeypatch, _recording_client(seen))
    monkeypatch.setattr(remote, "running_app_config", lambda: {})
    for source, message in ((io.BytesIO(), "empty stdin"), (BrokenPipe(b"partial"), "cannot read stdin")):
        monkeypatch.setattr(sys, "stdin", source)
        with pytest.raises(SystemExit, match=message):
            asyncio.run(remote.call_server("write", path="remefs://daily/a", mode="replace"))
    assert not seen


def test_cli_stdin_limit_counts_utf8_bytes_and_preserves_whitespace(monkeypatch):
    monkeypatch.setattr(stdin, "_MAX_STDIN_BYTES", 4)
    monkeypatch.setattr(sys, "stdin", io.StringIO(" 文"))
    assert stdin.fill_stdin("shell", {}) == {"cmd": " 文"}
    monkeypatch.setattr(sys, "stdin", io.BytesIO("中文".encode()))
    with pytest.raises(SystemExit, match="exceeds"):
        stdin.fill_stdin("shell", {})
    assert sys.stdin.tell() == 5


@pytest.mark.parametrize("backend", ["http", "mcp"])
def test_cli_resolves_aliases_from_inherited_config(tmp_path, monkeypatch, backend):
    """Custom aliases and built-in Job names resolve, independent of the transport."""
    config = tmp_path / "client.yaml"
    config.write_text(
        "extends: default\n"
        "service:\n"
        "  cli_aliases: {recall: search, cat: read}\n"
        "components: {llm: {default: {token: '${REME_TEST_SERVER_ONLY_TOKEN}'}}}\n",
    )
    monkeypatch.delenv("REME_TEST_SERVER_ONLY_TOKEN", raising=False)
    monkeypatch.setattr(remote, "running_app_config", lambda: None)
    seen = {}
    _set_client_backend(monkeypatch, _recording_client(seen))
    path = {"path": "remefs://daily/a.md"}
    for action, job, payload in (
        ("recall", "search", {"query": "hello"}),
        ("cat", "read", path),
        ("write", "write", {**path, "content": "hello"}),
        ("edit", "edit", {**path, "old": "hello", "new": "hi"}),
        ("apply_patch", "apply_patch", {"patch": "*** Begin Patch\n*** Delete File: daily/a.md\n*** End Patch"}),
        ("view_image", "view_image", path),
        ("read", "read", path),
        ("list", "list", {}),
    ):
        asyncio.run(remote.call_server(action, config=str(config), backend=backend, **payload))
        assert seen["action"] == job
        assert seen["payload"] == payload
        assert "cli_aliases" not in seen["client_kwargs"]


def test_cli_help_only_labels_visible_jobs(monkeypatch, capsys):
    """A mention in a description cannot advertise an alias for a hidden Job."""
    aliases = {"read": "reme_read", "cat": "reme_read", "write": "reme_write", "h": "help"}
    monkeypatch.setattr(remote, "running_app_config", lambda: {"service": {"cli_aliases": aliases}})
    seen = {}
    output = "🛠️ `reme_read` — See `reme_write` for updates.\n🛠️ `search` — Find notes\n✅"
    _set_client_backend(monkeypatch, _recording_client(seen, output=output))

    asyncio.run(remote.call_server("h"))

    assert seen["action"] == "help" and seen["payload"] == {}
    assert capsys.readouterr().out == (
        "🛠️ `read`, `cat` (`reme_read`) — See `reme_write` for updates.\n🛠️ `search` — Find notes\n✅\n"
    )


def test_cli_aliases_are_explicit_and_do_not_rewrite_one_shot_jobs(monkeypatch):
    """A service can have its own 'read' Job. One-shot startup always takes a Job name."""
    seen = {}
    _set_client_backend(monkeypatch, _recording_client(seen))
    monkeypatch.setattr(remote, "running_app_config", lambda: {"service": {"backend": "http"}})

    asyncio.run(remote.call_server("read"))

    assert seen["action"] == "read"
    name, _, _ = cli_start.local_job_config({"config": "default", "job": "read", "log_to_console": True})
    assert name == "read"


def test_no_job_parameter_collides_with_client_kwargs():
    """A job parameter named like a client option could never be set through the CLI."""
    reserved = set(remote._CLIENT_KWARGS) | {"backend"}  # pylint: disable=protected-access
    repo_root = Path(reme_module.__file__).resolve().parents[1]
    configs = sorted((repo_root / "reme" / "builtin" / "config").glob("*.yaml"))
    configs += sorted(repo_root.glob("plugins/*/src/*/plugin.yaml"))
    for config_path in configs:
        jobs = yaml.safe_load(config_path.read_text(encoding="utf-8")).get("jobs") or {}
        for job_name, job in jobs.items():
            properties = ((job or {}).get("parameters") or {}).get("properties") or {}
            clash = sorted(set(properties) & reserved)
            assert not clash, (
                f"{config_path.relative_to(repo_root)} job '{job_name}' declares client-reserved "
                f"parameters: {clash}"
            )


def test_call_server_uses_running_plugins_and_their_service_defaults(monkeypatch, capsys):
    """A bare client call can load the Client backend enabled by the running app."""
    seen = {}
    plugin_client = _recording_client(seen, output="plugin-ok", base=ComponentMixin)
    plugin_client.component_type = ComponentEnum.CLIENT

    manager = PluginManager(
        [
            Plugin(
                name="example",
                backends=(Backend("plugin-client", plugin_client),),
                config={
                    "service": {
                        "backend": "plugin-client",
                        "host": "127.0.0.9",
                        "port": 9911,
                        "cli_aliases": {"recall": "search"},
                    },
                },
            ),
        ],
    )
    monkeypatch.setattr(
        remote,
        "connection_config",
        lambda **_kwargs: {"service": {"backend": "http"}},
    )
    monkeypatch.setattr(remote, "running_app_config", lambda: {"plugins": ["example"]})

    def resolve_runtime(config):
        registry = create_application_registry()
        manager.register(registry)
        return PluginRuntime(config=manager.merge_config(config), registry=registry)

    monkeypatch.setattr(remote, "resolve_plugin_runtime", resolve_runtime)

    asyncio.run(remote.call_server("recall", query="hello"))

    assert seen["client_kwargs"]["host"] == "127.0.0.9"
    assert seen["client_kwargs"]["port"] == 9911
    assert seen["action"] == "search"
    assert seen["payload"] == {"query": "hello"}
    assert capsys.readouterr().out == "plugin-ok\n"


def test_call_server_uses_caller_config_when_running_config_cannot_be_replayed(tmp_path, monkeypatch, capsys):
    """An incomplete process replay can locate a port but cannot select the job client."""
    monkeypatch.delenv("REME_TEST_SERVER_ONLY_TOKEN", raising=False)
    server_config = tmp_path / "server.yaml"
    server_config.write_text("service: {backend: http, host: '${REME_TEST_SERVER_ONLY_TOKEN}'}\n")
    client_config = tmp_path / "client.yaml"
    client_config.write_text("service: {port: 8128}\n")
    proc = SimpleNamespace(
        info={"pid": 17, "cmdline": ["reme", "start", f"config={server_config}", "service.port=8127"]},
        cwd=lambda: str(tmp_path),
    )
    monkeypatch.setattr(discovery.psutil, "process_iter", lambda _attrs: iter([proc]))
    seen = {}
    _set_client_backend(monkeypatch, _recording_client(seen))

    asyncio.run(remote.call_server("version", config=str(client_config)))

    assert seen["client_kwargs"] == {"port": 8128}
    assert seen["payload"] == {}
    assert capsys.readouterr().out == "ok\n"


def test_cli_client_discovery_keeps_plugins_without_loading_provider_settings(tmp_path, monkeypatch):
    """A client process needs only the running service configuration and enabled plugins."""
    monkeypatch.delenv("REME_TEST_SERVER_ONLY_TOKEN", raising=False)
    path = tmp_path / "server.yaml"
    path.write_text(
        "plugins: [example]\nservice: {backend: http, port: 8127}\n"
        "components: {model: {default: {api_key: '${REME_TEST_SERVER_ONLY_TOKEN}'}}}\n",
    )
    proc = SimpleNamespace(
        info={"pid": 17, "cmdline": ["reme", "start", f"config={path}", "log_config=false"]},
        cwd=lambda: str(tmp_path),
    )
    monkeypatch.setattr(discovery.psutil, "process_iter", lambda _attrs: iter([proc]))

    assert remote.running_app_config() == {"plugins": ["example"], "service": {"backend": "http", "port": 8127}}


def test_call_server_skips_local_fallback_when_server_is_running(monkeypatch, capsys):
    """A usable running config prevents eager parsing of the local fallback."""
    seen = {}
    _set_client_backend(monkeypatch, _recording_client(seen))
    monkeypatch.setattr(remote, "running_app_config", lambda: {"service": {"backend": "http"}})

    def fail_local_resolution(**_kwargs):
        raise AssertionError("local fallback should not be resolved")

    monkeypatch.setattr(remote, "connection_config", fail_local_resolution)

    asyncio.run(remote.call_server("version"))

    assert seen["action"] == "version"
    assert seen["payload"] == {}
    assert capsys.readouterr().out == "ok\n"


def test_start_without_backend_never_probes_a_port(monkeypatch, tmp_path):
    path = tmp_path / "embedded.yaml"
    path.write_text("jobs: {}\n", encoding="utf-8")
    monkeypatch.setattr(start, "precheck_start", lambda _: pytest.fail("No configured listener"))
    with pytest.raises(ValueError, match="service backend"):
        start.start_application({"config": str(path)}, {}, {})


def test_stdio_keeps_the_protocol_output_clean(monkeypatch, tmp_path):
    observed = {}

    class Server:
        async def serve(self, app):
            observed["config"] = app.config

    monkeypatch.setattr(start, "create_service", lambda app, api_token: Server())
    monkeypatch.setattr(start, "precheck_start", lambda _: pytest.fail("stdio probed a port"))
    options = {"backend": "mcp", "transport": "stdio"}
    start.start_application({"service": options, "workspace_dir": str(tmp_path), "log_to_file": False}, {}, {})
    assert not observed["config"].log_to_console


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", [None, "streamable-http", "sse", "stdio"])
async def test_remote_cli_selects_embedded_mcp_only_for_streamable_http(monkeypatch, transport):
    seen = {}
    _set_client_backend(monkeypatch, _recording_client(seen))
    service = {"backend": "http", "port": 8950, "host": "localhost", "mcp_path": "/tools", "show_metadata": True}
    monkeypatch.setattr(remote, "running_app_config", lambda: {"service": service})

    options = {} if transport is None else {"transport": transport}
    await remote.call_server("version", backend="mcp", **options)
    expected = {"transport": transport or "streamable-http"}
    if transport in (None, "streamable-http"):
        expected.update(host="localhost", port=8950, mcp_path="/tools")
    assert seen["client_kwargs"] == expected
    assert seen["payload"] == {}


def test_remote_cli_uses_the_requested_worker_for_aliases_and_mcp(monkeypatch):
    """Two workers can serve different Jobs and MCP paths under the same alias."""
    workers = [
        (11, 10, "127.0.0.1", 8127, ["show=search", "--mcp-path=/first"]),
        (21, 20, "127.0.0.1", 8128, ["show=read", "--mcp-path=/second"]),
    ]
    monkeypatch.setattr(discovery, "running_http_workers", lambda: iter(workers))
    seen = {}
    _set_client_backend(monkeypatch, _recording_client(seen))
    for selection in ({"port": 8128}, {"service": {"port": 8128}}):
        asyncio.run(remote.call_server("show", backend="mcp", **selection))
        assert seen["action"] == "read"
        assert seen["client_kwargs"] == {
            "host": "127.0.0.1",
            "port": 8128,
            "mcp_path": "/second",
            "transport": "streamable-http",
        }
        assert seen["payload"] == {}
