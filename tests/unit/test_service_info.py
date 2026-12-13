"""Public service discovery and managed fields use the invoking transport's visibility."""

import httpx
import pytest
from fastmcp import Client

from reme.services import create_service
from reme import Application
from reme.config import resolve_app_config
from reme.schema.client_info import ClientInfo
from reme.steps.system.service_info import InfoRequest


def test_service_discovery_fields_match_the_public_contract():
    """Every field advertised to MCP clients can be requested and returned."""
    schema = resolve_app_config(config="studio", log_config=False)["jobs"]["service_info"]["parameters"]
    advertised = schema["properties"]["fields"]["items"]["enum"]
    request = InfoRequest.model_validate({"fields": advertised})
    assert set(request.fields) == set(ClientInfo.model_fields)


@pytest.mark.asyncio
async def test_select_fields_and_transport_visibility(tmp_path, monkeypatch):
    config = resolve_app_config(
        config="studio",
        workspace_dir=str(tmp_path),
        enable_logo=False,
        log_to_file=False,
        log_config=False,
        service={"backend": "http", "jobs": ["service_info", "version", "chat", "upload"]},
    )
    async with Application(**config) as app:
        service = create_service(app, api_token="instance")
        service.build_service(app)
        service.add_jobs(app)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=service.api), base_url="http://localhost"
        ) as client:
            assert (await client.post("/service_info", json={"fields": ["jobs"]})).status_code == 401
            client.headers["X-ReMe-API-Token"] = "instance"
            result = (await client.post("/service_info", json={"fields": ["jobs", "launch_config"]})).json()
            assert result["answer"] == {
                "jobs": ["chat", "service_info", "upload", "version"],
                "launch_config": None,
            }
            result = (
                await client.post("/service_info", json={"fields": ["job_status"], "job_filter": {"name": "chat"}})
            ).json()
            assert result["answer"]["job_status"] == {"chat": []}

            def unused(**kwargs):
                pytest.fail("unrequested execution history was evaluated")

            monkeypatch.setattr(app.context.history, "get_job_status", unused)
            for fields in ([], ["version"], ["api_key"]):
                assert not (await client.post("/service_info", json={"fields": fields})).json()["success"]
            assert (await client.post("/version", json={})).json()["success"]
        async with Client(service.mcp_server) as client:
            tools = sorted(tool.name for tool in await client.list_tools())
            assert tools == ["reme_service_info", "reme_version"]
            result = await client.call_tool("reme_service_info", {"fields": ["jobs"]})
            assert result.structured_content == {"jobs": ["service_info", "version"]}
