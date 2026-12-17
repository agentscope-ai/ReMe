"""Cross-component regression tests using isolated workspaces and offline providers."""

import asyncio
from unittest.mock import patch

import pytest

from reme import Application, __version__
from reme.components.agent.agent_wrapper import AsAgentWrapper
from reme.components.index.tag import LocalTagIndex
from reme.jobs import StreamJob
from reme.services import create_service
from reme.services.cli.local import run_local
from reme.services.mcp.tools import make_mcp_job_tool
from reme.config import resolve_app_config
from reme.core.job_scope import service_tool_scope, visible_jobs
from reme.enumeration import ChunkEnum
from reme.schema import StreamChunk


def configuration(tmp_path, preset="file_system"):
    return resolve_app_config(
        config=preset,
        workspace_dir=str(tmp_path),
        log_to_file=False,
        log_to_console=False,
        enable_logo=False,
        log_config=False,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("storage", ["local", "sqlite"])
async def test_replacing_filesystem_rebinds_snapshots_and_subscriptions(tmp_path, storage):
    config = configuration(tmp_path)
    config["components"]["storage"] = {"local": {"backend": storage}}
    async with Application(**config) as app:
        components = app.context.components
        fs = components["file_system"]["default"]
        indexes = [components[k]["default"] for k in ("keyword_index", "tag_index", "file_graph")]
        for index in indexes:
            await index.refresh()
        count = len(fs.storage.subscriptions)
        replacement = await app.replace_component(
            "file_system", "default", config=app.config.components["file_system"]["default"]
        )
        assert not fs.is_started and all(not index.is_started for index in indexes)
        assert len(replacement.storage.subscriptions) == count
        for old in indexes:
            index = components[old.component_type]["default"]
            assert index.file_system is replacement and index.snapshot.fs is replacement
            await index.refresh()
        cmd = "printf '%s' '---\nmemory_tags: [Live]\n---\ntoday' > remefs://daily/live.md"
        assert (await app.run_job("shell", cmd=cmd)).success
        for old in indexes:
            await components[old.component_type]["default"].refresh()
        result = await app.run_job("search", tags=["Live"])
        assert [row["path"] for row in result.answer["items"]] == ["daily/live.md"]
    async with Application(**config) as restored:
        await restored.context.components["tag_index"]["default"].refresh()
        result = await restored.run_job("search", tags=["Live"])
        assert result.success and len(result.answer["items"]) == 1


@pytest.mark.asyncio
async def test_failed_index_restore_keeps_live_generation(tmp_path):
    async with Application(**configuration(tmp_path)) as app:
        fs = app.context.components["file_system"]["default"]
        tag = app.context.components["tag_index"]["default"]
        await tag.refresh()
        subscriptions = set(fs.storage.subscriptions)
        with patch.object(LocalTagIndex, "_start", side_effect=RuntimeError("restore failed")):
            with pytest.raises(RuntimeError, match="restore failed"):
                await app.replace_component(
                    "file_system", "default", config=app.config.components["file_system"]["default"]
                )
        assert app.context.components["file_system"]["default"] is fs and fs.is_started
        assert set(fs.storage.subscriptions) == subscriptions
        cmd = "printf '%s' '---\nmemory_tags: [After]\n---\nok' > remefs://daily/after.md"
        assert (await app.run_job("shell", cmd=cmd)).success
        await tag.refresh()
        assert (await app.run_job("search", tags=["After"])).answer["items"]


@pytest.mark.asyncio
async def test_search_tolerates_trusted_tool_context_only(tmp_path):
    async with Application(**configuration(tmp_path)) as app:
        cmd = "printf '%s' '---\nmemory_tags: [Tools]\n---\nok' > remefs://daily/tool.md"
        assert (await app.run_job("shell", cmd=cmd)).success
        await app.context.components["tag_index"]["default"].refresh()
        context = app.context
        options = {"tags": ["Tools"]}
        direct = await app.run_job("search", **options)
        assert direct.success and direct.answer["items"]
        assert not (await app.run_job("search", tagz=["Tools"])).success
        agent = AsAgentWrapper(as_llm="", app_context=context)
        (tool,) = agent._job_tools({"job_tools": ["search"], "tool_context_id": "session"})
        assert "daily/tool.md" in (await tool(**options)).content[0].text
        mcp = make_mcp_job_tool(
            context.jobs["search"],
            registered_names={"search"},
            injected_job_kwargs={"tool_context_id": "session"},
            tool_error_on_failure=True,
        )
        assert "daily/tool.md" in str((await mcp.run(options)).content)
        with service_tool_scope({"search"}):
            with service_tool_scope({"version"}):
                assert list(visible_jobs(context)) == []
            assert list(visible_jobs(context)) == ["search"]


@pytest.mark.asyncio
async def test_selected_speech_revision_and_atomic_updates(tmp_path):
    config = configuration(tmp_path, "studio")
    config["components"]["tts"]["alternate"] = {"backend": "dashscope", "voice": "first", "api_key": "hidden"}
    config["jobs"]["tts"]["enabled"] = True
    config["jobs"]["tts"]["steps"][0]["tts"] = "alternate"
    async with Application(**config) as app:

        async def revision():
            result = await app.run_job("service_info", fields=["speech_revision"])
            assert result.success and "hidden" not in str(result.answer)
            return result.answer["speech_revision"]

        before = await revision()
        await app.update_component("tts", "default", voice="unused")
        assert await revision() == before
        with pytest.raises(AttributeError, match="is_started"):
            await app.update_component("tts", "alternate", voice="bad", is_started=False)
        with pytest.raises(TypeError, match="parameters"):
            await app.update_component("tts", "alternate", voice="bad", parameters=[])
        assert app.context.components["tts"]["alternate"].voice == "first"
        assert await revision() == before
        await app.update_component("tts", "alternate", voice="next")
        assert await revision() != before


@pytest.mark.asyncio
async def test_stream_backpressure_and_cli_cleanup(tmp_path, capsys):
    sizes = []
    released = asyncio.Event()

    class Producer(StreamJob):
        async def __call__(self, *, stream_queue):
            sizes.append(stream_queue.maxsize)
            try:
                while True:
                    await stream_queue.put(StreamChunk(chunk="one"))
            finally:
                released.set()

    app = Application(
        workspace_dir=str(tmp_path),
        jobs={"version_stream": {"backend": "stream", "stream_queue_size": 1, "steps": [{"backend": "version_step"}]}},
        log_to_file=False,
        enable_logo=False,
    )
    await run_local(app, "version_stream", {})
    assert not app.is_started
    assert __version__ in capsys.readouterr().out
    async with app:
        chunks = [chunk async for chunk in app.run_stream_job("version_stream")]
        assert [c.chunk_type for c in chunks] == [ChunkEnum.CONTENT, ChunkEnum.DONE]
        assert chunks[0].chunk == __version__
        app.context.jobs["producer"] = Producer(name="producer", stream_queue_size=1)
        stream = app.run_stream_job("producer")
        assert (await anext(stream)).chunk == "one"
        await stream.aclose()
        assert sizes == [1] and released.is_set()


@pytest.mark.asyncio
async def test_embedded_application_needs_no_listener(tmp_path):
    config = configuration(tmp_path)
    config.pop("service")
    async with Application(**config) as app:
        assert not hasattr(app.context, "service")
        assert (await app.run_job("version")).answer == __version__
        with pytest.raises(ValueError, match="service backend"):
            create_service(app)


def cron_app(tmp_path):
    return Application(
        workspace_dir=str(tmp_path),
        log_to_file=False,
        log_to_console=False,
        enable_logo=False,
        service={"backend": "http", "jobs": ["nightly"]},
        jobs={
            "nightly": {
                "backend": "cron",
                "enable_serve": True,
                "cron": "0 3 * * *",
                "init_steps": [{"backend": "version_step"}],
                "steps": [{"backend": "health_check_step"}],
                "parameters": {"type": "object", "additionalProperties": False},
            },
            "internal": {"backend": "cron", "cron": "0 3 * * *"},
        },
    )


@pytest.mark.asyncio
async def test_cron_http_and_mcp_expose_the_same_two_phases(tmp_path):
    import httpx
    from fastmcp import Client

    app = cron_app(tmp_path)
    service = create_service(app, api_token="")
    service.build_service(app)
    service.add_jobs(app)
    async with (
        app,
        httpx.AsyncClient(transport=httpx.ASGITransport(app=service.api), base_url="http://127.0.0.1") as http,
        Client(service.mcp_server) as mcp,
    ):
        assert (await http.post("/internal", json={})).status_code == 404
        (tool,) = await mcp.list_tools()
        assert tool.name == "reme_nightly"
        phase = tool.input_schema["properties"]["phase"]
        assert phase["enum"] == ["init", "scheduled"] and phase["default"] == "scheduled"
        for args, expected in (({}, "healthy"), ({"phase": "init"}, __version__), ({"phase": "scheduled"}, "healthy")):
            result = (await http.post("/nightly", json=args)).json()
            assert result["success"] and result["answer"] == expected
            assert (await mcp.call_tool("reme_nightly", args)).content[0].text == expected
        assert not (await http.post("/nightly", json={"phase": "both"})).json()["success"]
        assert app.context.history.get_job_count("nightly") == 7


@pytest.mark.asyncio
@pytest.mark.parametrize("args,expected", [({}, "healthy"), ({"phase": "init"}, __version__)])
async def test_local_cron_runs_only_requested_phase(tmp_path, capsys, args, expected):
    app = cron_app(tmp_path)
    await run_local(app, "nightly", args)
    assert capsys.readouterr().out.strip() == expected
    assert app.context.history.get_job_count("nightly") == 1
    assert app.context.schedule_cron


@pytest.mark.asyncio
@pytest.mark.parametrize("preset", ["default", "studio"])
async def test_http_and_mcp_publish_only_supported_jobs(tmp_path, preset):
    config = configuration(tmp_path, preset)
    app = Application(**config)
    http = create_service(app, api_token="")
    http.build_service(app)
    http.add_jobs(app)
    public = {
        name
        for name, job in app.config.jobs.items()
        if job.enabled and job.enable_serve and job.backend != "background"
    }
    text_jobs = {"read", "write", "edit"}
    assert public & text_jobs == ({"read", "write"} if preset == "studio" else set())
    agent = AsAgentWrapper(as_llm="", app_context=app.context)
    available = {job.name for job in agent._resolve_job_tools("all")}
    assert available == public - text_jobs - {"upload", "download", "chat"}
    assert {"shell", "apply_patch", "python", "view_image"} <= available
    for name in text_jobs:
        with pytest.raises(ValueError if name in public else KeyError):
            agent._resolve_job_tools([name])
    tools = {f"reme_{name}" for name in available}
    assert {r.path for r in http.api.routes if "POST" in (r.methods or ())} == {f"/{name}" for name in public}
    assert {tool.name for tool in await http.mcp_server.list_tools()} == tools

    config["service"] = {"backend": "mcp", "transport": "stdio"}
    app = Application(**config)
    mcp = create_service(app)
    mcp.build_service(app)
    mcp.add_jobs(app)
    assert {tool.name for tool in await mcp.mcp_server.list_tools()} == tools
