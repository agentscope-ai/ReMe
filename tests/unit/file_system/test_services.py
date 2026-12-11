import asyncio
import shutil
import sys

import httpx
import pytest
from fastmcp import Client

from reme import Application
from reme.config import resolve_app_config
from reme.components.file_system import CallScope
from reme.core.context import RuntimeContext
from reme.schema.shell import ReadRequest
from reme.steps.file_system import ReadStep


@pytest.mark.asyncio
async def test_jobs_http_and_mcp_share_the_same_operations(tmp_path, monkeypatch):
    isolated_python = sys.platform in ("darwin", "linux") and shutil.which(
        "sandbox-exec" if sys.platform == "darwin" else "bwrap"
    )
    monkeypatch.setenv("REME_SERVICE_INFO", "")
    app = Application(
        **resolve_app_config(
            config="reme_shell", workspace_dir=str(tmp_path), enable_logo=False, log_to_file=False, log_config=False
        )
    )
    async with app:
        created = await app.context.jobs["reme_write"](path="digest/a.md", content="hello\n")
        assert created.success, created
        version = created.answer["version"]
        service = app.context.service
        service.build_service(app, api_token="")
        service.add_jobs(app)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=service.service), base_url="http://127.0.0.1"
        ) as client:
            response = await client.post(
                "/reme_edit", json=dict(path="digest/a.md", old="hello", new="world", expected_version=version)
            )
            assert response.status_code == 200 and response.json()["success"]
            response = await client.post("/reme_read", json={"path": "digest/a.md"})
            assert response.status_code == 200 and response.json()["answer"]["content"] == "world\n"
            response = await client.post("/reme_write", json={"path": "digest/http.md", "content": "from HTTP"})
            assert response.status_code == 200 and response.json()["success"]
            response = await client.post("/reme_shell", json={"cmd": "cat digest/a.md"})
            assert response.json()["answer"] == "world\n"
            response = await client.post(
                "/reme_python", json={"code": "print(reme.read('digest/a.md').content, end='')", "execution_timeout": 5}
            )
            if isolated_python:
                assert response.json()["success"] and response.json()["answer"] == "world\n"
            else:
                assert not response.json()["success"]
                assert response.json()["metadata"]["reme_python"]["error"]["code"] == "unsupported_platform"
            response = await client.post("/reme_read", json={"path": "digest/a.md", "file_system": "other"})
            assert response.status_code == 200 and not response.json()["success"]
        async with Client(service.mcp_server) as client:
            names = {tool.name for tool in await client.list_tools()}
            assert names == {"reme_read", "reme_edit", "reme_write", "reme_view_image", "reme_shell", "reme_python"}
            result = await client.call_tool("reme_write", {"path": "digest/mcp.md", "content": "hello"})
            assert not result.is_error
            result = await client.call_tool("reme_edit", {"path": "digest/mcp.md", "old": "hello", "new": "world"})
            assert not result.is_error
            result = await client.call_tool("reme_read", {"path": "digest/mcp.md"})
            assert not result.is_error and "world" in str(result.content)
            result = await client.call_tool("reme_read", {"path": "digest/a.md"})
            assert not result.is_error
            assert "world" in str(result.content)
            result = await client.call_tool("reme_shell", {"cmd": "cat digest/a.md"})
            assert not result.is_error and result.content[0].text == "world\n"
            if isolated_python:
                result = await client.call_tool("reme_python", {"code": "print(1+1)", "execution_timeout": 5})
                assert not result.is_error and result.content[0].text == "2\n"
        fs = app.context.components["file_system"]["default"]
        doc = await fs.read(ReadRequest(path="digest/a.md"), scope=CallScope.from_config(read_paths=["digest"]))
        assert doc.content == "world\n"


@pytest.mark.asyncio
async def test_composed_step_validates_only_its_explicit_request(filesystem, scope):
    (filesystem.workspace_path / "digest/a.md").write_text("hello")
    step = ReadStep(file_system=filesystem, request_key="file_request", read_paths=["digest"])
    context = RuntimeContext(intermediate="keep", file_request={"path": "digest/a.md"})
    result = await step(context)
    assert result.success and result.answer["content"] == "hello"
    assert context.data["intermediate"] == "keep"
    with pytest.raises(ValueError):
        await step(RuntimeContext(file_request={"path": "digest/a.md", "root": "/"}))


@pytest.mark.asyncio
async def test_one_shot_cli_uses_the_normal_lifecycle(tmp_path):
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "reme.reme",
        "start",
        "config=reme_shell",
        "job=reme_write",
        f"workspace_dir={tmp_path}",
        "path=digest/cli.md",
        "content=hello",
        "enable_logo=false",
        "log_to_file=false",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=20)
    assert process.returncode == 0, (stdout, stderr)
    assert (tmp_path / "digest/cli.md").read_text() == "hello"
