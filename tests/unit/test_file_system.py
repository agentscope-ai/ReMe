"""Core workspace operations and public entry points."""

import subprocess
import sys

import httpx
import pytest
from fastmcp import Client

from reme.services import create_service


def test_cli_patch_from_stdin(tmp_path):
    subprocess.run(
        [
            sys.executable,
            "-m",
            "reme.reme",
            "start",
            "config=file_system",
            "job=apply_patch",
            f"workspace_dir={tmp_path}",
            "enable_logo=false",
            "log_to_file=false",
        ],
        input="*** Begin Patch\n*** Add File: digest/cli.md\n+中文 $HOME\n*** End Patch\n".encode(),
        check=True,
        timeout=60,
    )
    assert (tmp_path / "digest/cli.md").read_bytes() == "中文 $HOME\n".encode()


@pytest.mark.asyncio
async def test_frontmatter_rejects_stale_edits(make_app):
    async with make_app() as app:
        path = "remefs://digest/note.md"
        assert (await app.run_job("shell", cmd=f"echo hello > {path}")).success
        field = dict(path=path, key="description")
        first = await app.run_job("update_frontmatter", **field, value="first")
        assert first.success
        version = first.answer["version"]
        second = await app.run_job("update_frontmatter", **field, value="second", expected_version=version)
        assert second.success and second.answer["changed"]
        stale = await app.run_job("update_frontmatter", **field, value="stale", expected_version=version)
        assert not stale.success and "version changed" in stale.answer
        assert "description: second" in (await app.run_job("shell", cmd=f"cat {path}")).answer


@pytest.mark.asyncio
async def test_workspace_lock_released_on_close(make_app):
    async with make_app():
        with pytest.raises(RuntimeError, match="already in use"):
            await make_app().start()
    async with make_app() as reopened:
        assert reopened.is_started


@pytest.mark.asyncio
async def test_python_reads_shell_output_without_a_model(make_app):
    async with make_app() as app:
        assert "agent_wrapper" not in app.context.components
        assert (await app.run_job("shell", cmd="echo hello > remefs://digest/a.md")).success
        result = await app.run_job("python", code="print(reme.cat('remefs://digest/a.md').text, end='')")
        assert result.success and result.answer == "hello\n"


@pytest.mark.asyncio
async def test_search_after_restart(make_app):
    async with make_app() as app:
        cmd = "printf '%s' '---\nmemory_tags: [Live]\n---\ntoday' > remefs://daily/live.md"
        assert (await app.run_job("shell", cmd=cmd)).success
    async with make_app() as app:
        await app.context.components["tag_index"]["default"].refresh()
        result = await app.run_job("search", tags=["Live"])
        assert [item["path"] for item in result.answer["items"]] == ["daily/live.md"]


def http_service(app):
    service = create_service(app, api_token="")
    service.build_service(app)
    service.add_jobs(app)
    return service


@pytest.mark.asyncio
async def test_http_and_mcp_share_workspace(make_app):
    async with make_app() as app:
        service = http_service(app)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=service.api), base_url="http://127.0.0.1"
        ) as http:
            patch = "*** Begin Patch\n*** Add File: digest/a.md\n+hello\n*** End Patch"
            assert (await http.post("/apply_patch", json={"patch": patch})).json()["success"]
        async with Client(service.mcp_server) as mcp:
            result = await mcp.call_tool("reme_shell", {"cmd": "cat remefs://digest/a.md"})
            assert result.content[0].text == "hello\n"


@pytest.mark.asyncio
async def test_service_and_job_permissions_intersect(make_app, tmp_path):
    (tmp_path / "workspace/daily/shared").mkdir(parents=True)
    async with make_app(
        jobs={"apply_patch": {"_allowed_paths": ["daily"]}},
        service={"injected_job_kwargs": {"_allowed_paths": ["daily/shared", "digest"]}},
    ) as app:
        service = http_service(app)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=service.api), base_url="http://127.0.0.1"
        ) as http:
            for directory in ("daily", "digest", "daily/shared"):
                patch = f"*** Begin Patch\n*** Add File: {directory}/note.md\n+note\n*** End Patch"
                result = await http.post("/apply_patch", json={"patch": patch})
                assert result.json()["success"] == (directory == "daily/shared"), result.text
                assert (tmp_path / "workspace" / directory / "note.md").exists() == (directory == "daily/shared")
