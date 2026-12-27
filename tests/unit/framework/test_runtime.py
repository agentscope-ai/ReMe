import subprocess
import sys

import pytest

from reme import __version__
from reme.app import Application
from reme.app.config import ServiceConfig
from reme.app.schema import MCPConfig
from reme.app.services import Access


def test_embedded_app_leaves_servers_and_probes_unloaded():
    # The test runner itself has already imported service dependencies.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from reme.app import Application
from reme.app import services

clients = {"reme.app.components.service_client", "reme.app.components.daemon_client"}
assert "reme.application" not in sys.modules and clients.isdisjoint(sys.modules)
assert "HttpService" in dir(services)
Application()
deferred = {"croniter", "fastapi", "fastmcp", "httpx", "jsonschema", "psutil", "uvicorn",
            "reme.app.daemon", "reme_engine", "reme.application"}
assert not (unexpected := deferred & sys.modules.keys()), unexpected
""",
        ],
        check=True,
    )


async def test_version_job_reports_framework_version():
    async with Application() as app:
        response = await app.call("version")
        assert response.answer == response.metadata["framework_version"] == __version__


def test_management_jobs_are_managed_and_private():
    class Other(Application):
        app_name = "other"

    assert Other.defaults is None
    assert Other.logo == ""
    assert Other.plugin_group() == "other.plugins"
    assert set(Application.plan({}).explain()["http"]) == {"help", "version", "health_check"}
    assert "manage_service" not in Application().config.jobs
    plan = Application.plan({"jobs": {"builtin.manage_service": {"expose": True}}}, managed=True)
    assert "manage_service" in plan.explain()["http"]
    assert "manage_task" not in plan.explain()["http"]
    assert "manage_task" in plan.config.jobs


def test_service_configuration_and_client_urls():
    with pytest.raises(ValueError, match=r"service\.backend"):
        Application(service={"backend": "mcp"})
    assert ServiceConfig(token_env="TEST_TOKEN").client_url == "http://127.0.0.1:8080"
    assert ServiceConfig(token_env="TEST_TOKEN", host="0.0.0.0", port=9090).client_url == "http://127.0.0.1:9090"
    for host in ("::", "::1", "[::1]"):
        assert ServiceConfig(token_env="TEST_TOKEN", host=host).client_url == "http://[::1]:8080"


def test_mcp_names_are_literal_and_scoped_to_the_transport():
    mcp = MCPConfig(prefix="demo.v1-")
    assert mcp.tool_name("demo") == "demo.v1-demo"
    assert len(mcp.tool_name("a" * 120)) == 128
    with pytest.raises(ValueError, match="128 characters"):
        mcp.tool_name("a" * 121)
    with pytest.raises(ValueError, match="prefix"):
        MCPConfig(prefix="bad prefix/")


def test_only_loopback_permits_an_empty_token(monkeypatch):
    monkeypatch.delenv("APPLICATION_TOKEN", raising=False)
    with pytest.raises(ValueError, match="authentication"):
        Access(Application(service={"host": "0.0.0.0"}))
    assert Access(Application()).authenticate({}, "http").protocol == "http"
