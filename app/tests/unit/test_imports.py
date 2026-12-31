import subprocess
import sys

import pytest


def test_public_contracts_are_shared_across_package_entries():
    import reme_app
    from reme_app import config, core, jobs, schema, utils

    for package in (config, core, jobs, schema):
        for name in set(package.__all__).intersection(reme_app.__all__):
            assert getattr(package, name) is getattr(reme_app, name)

    assert {"LaunchEnvironment", "Routes", "RuntimePlan"} <= set(config.__all__)
    assert {"Application", "BoundTool", "Caller", "Paths", "Ref", "Registry", "register"} <= set(core.__all__)
    assert {"Binding", "PositiveInt", "StrictModel", "Timeout", "ViewImageResult"} <= set(schema.__all__)
    assert {"PromptHandler", "complete_in_thread", "finish_cleanup"} <= set(utils.__all__)
    assert jobs.JobContext is reme_app.JobContext
    assert "JobContext" in jobs.__all__
    assert "Job" not in jobs.__all__


def test_tasks_and_local_jobs_leave_remote_clients_and_servers_unloaded(tmp_path):
    # The test runner itself has already imported service dependencies.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import asyncio
import sys
from reme_app import Application
from reme_app.utils import resolve_timezone

assert resolve_timezone("UTC").key == "UTC"
assert {"yaml", "tzlocal", "reme", "reme_app.services", "starlette", "mcp", "fastmcp"}.isdisjoint(sys.modules)

from reme_app.services.cli import cli

assert asyncio.run(cli(Application, ["task", "help"])) == []
runtime = {"reme_app.jobs.job", "reme_app.jobs.executor", "reme_app.core.component_graph",
           "reme_app.core.schedules", "reme_app.steps.system", "reme_app.steps.management"}
assert not (unexpected := runtime & sys.modules.keys()), unexpected

result = asyncio.run(cli(Application, ["run", "version", "--json"]))
assert result["success"] and result["answer"] == Application.version
assert "reme_app.jobs.executor" in sys.modules
deferred = {"croniter", "fastapi", "fastmcp", "httpx", "jsonschema", "psutil", "uvicorn",
            "reme_app.daemon", "reme_engine", "reme.core", "reme_app.services.http",
            "reme_app.components.service_client", "reme_app.components.daemon_client"}
assert not (unexpected := deferred & sys.modules.keys()), unexpected
""",
        ],
        cwd=tmp_path,
        check=True,
    )


def test_http_only_mounts_enabled_extensions():
    script = """
import sys
from reme_app import Application
from reme_app.services.http import HttpService

app = Application(service={"mcp": {"enabled": False}})
service = HttpService(app)
assert service.mcp is None
deferred = {"fastmcp", "reme_app.services.mcp", "reme_app.services.web", "reme_app.services.routes"}
assert not (unexpected := deferred & sys.modules.keys()), unexpected
"""
    subprocess.run([sys.executable, "-c", script], check=True)


@pytest.mark.parametrize(
    "target, deferred",
    [
        ("codex_app_server", ("codex_app_server.sdk", "agent_wrapper")),
        ("codex_app_server.sdk", ("agent_wrapper",)),
        ("agent_wrapper", ("agent_wrapper.codex", "agent_wrapper.claude_code", "codex_app_server")),
        ("agent_wrapper.codex", ("agent_wrapper.claude_code", "anthropic_relay")),
        ("agent_wrapper.claude_code", ("agent_wrapper.codex", "codex_app_server")),
    ],
)
def test_agent_imports_are_isolated(target, deferred):
    script = """
import importlib, sys

prefix = "reme_app.components."
importlib.import_module(prefix + sys.argv[1])
forbidden = {prefix + name for name in sys.argv[2:]}
forbidden.update({"reme", "agentscope", "claude_agent_sdk", "openai_codex"})
assert not (unexpected := forbidden & sys.modules.keys()), unexpected
"""
    subprocess.run([sys.executable, "-c", script, target, *deferred], check=True)
