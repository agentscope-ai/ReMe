"""Verify the tool declarations the real app-server sends to a loopback model."""

import asyncio
import json

import pytest


def _tool_specs(request):
    specs = list(request.get("tools", []))
    for item in request["input"]:
        if item["type"] == "additional_tools":
            specs.extend(item["tools"])
    for tool in specs:
        if tool["type"] == "namespace":
            yield from tool["tools"]
        else:
            yield tool


@pytest.mark.asyncio
async def test_native_tools_are_isolated_across_codex_threads(codex):
    """Check native, ReMe-only and empty tool sets on one SDK process."""
    make_app, requests = codex
    wrappers = {
        "default": {"base_system_prompt": "Keep this prompt.", "job_tools": ["version"]},
        "native": {"native_tools": True},
        "empty": {"job_tools": []},
    }
    async with (
        asyncio.timeout(60),
        make_app("file_system", model="gpt-6.3-astra", jobs=["version"], wrappers=wrappers) as app,
    ):
        agents = app.context.components["agent_wrapper"]

        async def run(name="default", **kwargs):
            result = await agents[name].reply("Say done.", **kwargs)
            assert result["status"] == "completed", result["error"]
            if name == "default":
                assert "Keep this prompt." in str(requests[-1])
                assert agents[name].prompt.get_prompt("base_system_prompt").splitlines()[0] not in str(requests[-1])
            return result["session_id"], list(_tool_specs(requests[-1]))

        session, regular = await run()
        assert [tool["name"] for tool in regular] == ["reme_version"]
        _, native = await run("native")
        native_schema = json.dumps(native)
        assert all(name in native_schema for name in ("exec_command", "apply_patch", "reme_version"))
        _, resumed = await run(resume=session)
        _, forked = await run(resume=session, fork_session=True)
        assert resumed == forked == regular
        source = await agents["default"].create_session()
        child = await agents["default"].create_session(resume=source, fork_session=True)
        _, initial = await run(resume=child)
        assert initial == regular
        _, empty = await run("empty")
        assert empty == []
        _, custom_model = await run(model="probe")
        assert [tool["name"] for tool in custom_model] == ["reme_version"]


@pytest.mark.asyncio
@pytest.mark.parametrize("job_tools", [[], ["version"]])
async def test_codex_prompt_and_tools_survive_restart_and_fork_before_first_turn(codex, job_tools):
    make_app, requests = codex

    def start(prompt):
        wrappers = {"default": {"base_system_prompt": prompt, "job_tools": job_tools}}
        return make_app("file_system", jobs=["version"], wrappers=wrappers)

    async with start("Original prompt.") as app:
        agent = app.context.components["agent_wrapper"]["default"]
        source = await agent.create_session()
        path = await agent.get_session_path(source)
        assert not requests

    with path.open("rb") as stream:
        metadata = json.loads(stream.readline())
    assert metadata["type"] == "session_meta"
    assert metadata["payload"]["multi_agent_version"] == "disabled"

    async with start("Replacement prompt.") as app:
        agent = app.context.components["agent_wrapper"]["default"]
        child = await agent.create_session(resume=source, fork_session=True)
        assert not requests

        async def check(expected, **options):
            reply = await agent.reply("Say done.", **options)
            assert reply["status"] == "completed", reply["error"]
            assert [tool["name"] for tool in _tool_specs(requests[-1])] == [f"reme_{name}" for name in job_tools]
            request = str(requests[-1])
            assert request.count(expected) == 1
            assert request.count("Original prompt.") + request.count("Replacement prompt.") == 1

        await check("Original prompt.", resume=source)
        await check("Original prompt.", session_id=source)
        await check("Original prompt.", resume=child)
        await check("Original prompt.", resume=source, fork_session=True)
        await check("Replacement prompt.")


@pytest.mark.asyncio
@pytest.mark.parametrize("ephemeral", [False, True])
async def test_empty_fork_keeps_parent_prompt_with_another_wrapper(codex, ephemeral):
    make_app, requests = codex
    wrappers = {
        "default": {"base_system_prompt": "Parent prompt.", "job_tools": ["version"]},
        "other": {"base_system_prompt": "Other prompt.", "job_tools": ["version"]},
    }
    async with make_app("file_system", jobs=["version"], wrappers=wrappers) as app:
        agents = app.context.components["agent_wrapper"]
        source = await agents["default"].create_session(ephemeral=ephemeral)
        child = await agents["other"].create_session(resume=source, fork_session=True)
        assert not requests
        result = await agents["other"].reply("Say done.", resume=child)
        assert result["status"] == "completed", result["error"]
        assert str(requests[-1]).count("Parent prompt.") == 1
        assert "Other prompt." not in str(requests[-1])
        assert [tool["name"] for tool in _tool_specs(requests[-1])] == ["reme_version"]


@pytest.mark.asyncio
@pytest.mark.parametrize("original,replacement", [(["version"], ["help"]), (["version"], []), ([], ["version"])])
async def test_changed_codex_tools_fail_before_dispatch_even_after_restart(codex, original, replacement):
    make_app, requests = codex

    def start():
        wrappers = {"default": {"job_tools": original}, "other": {"job_tools": replacement}}
        return make_app("file_system", jobs=["version", "help"], wrappers=wrappers)

    async def check(app, source):
        other = app.context.components["agent_wrapper"]["other"]
        with pytest.raises(ValueError, match="Start a new session"):
            await other.reply("Test", resume=source)
        with pytest.raises(ValueError, match="Start a new session"):
            await other.create_session(resume=source, fork_session=True)
        assert not requests

    async with start() as app:
        source = await app.context.components["agent_wrapper"]["default"].create_session()
        await check(app, source)
    async with start() as app:
        await check(app, source)
        agent = app.context.components["agent_wrapper"]["default"]
        assert (await agent.reply("Test", resume=source))["status"] == "completed"
        assert [tool["name"] for tool in _tool_specs(requests[-1])] == ["reme_" + name for name in original]


@pytest.mark.asyncio
async def test_codex_rejects_changed_tool_schema_with_same_name(codex):
    make_app, requests = codex
    wrappers = {"default": {"job_tools": ["shell"]}}
    async with make_app("file_system", wrappers=wrappers) as app:
        source = await app.context.components["agent_wrapper"]["default"].create_session()
    async with make_app("file_system", wrappers=wrappers) as app:
        agent = app.context.components["agent_wrapper"]["default"]
        with pytest.raises(ValueError, match="Start a new session"):
            await agent.reply("Test", resume=source, injected_job_kwargs={"cmd": "pwd"})
        assert not requests


@pytest.mark.asyncio
async def test_codex_cannot_reuse_a_live_thread_with_native_tools_disabled(codex):
    make_app, requests = codex
    wrappers = {"default": {"native_tools": True}, "restricted": {"native_tools": False}}
    async with make_app("file_system", jobs=["version"], wrappers=wrappers) as app:
        agents = app.context.components["agent_wrapper"]
        source = await agents["default"].create_session()
        with pytest.raises(ValueError, match="native_tools"):
            await agents["restricted"].reply("Test", resume=source)
        assert not requests

    async with make_app("file_system", jobs=["version"], wrappers=wrappers) as app:
        agent = app.context.components["agent_wrapper"]["restricted"]
        assert (await agent.reply("Test", resume=source))["status"] == "completed"
        assert [tool["name"] for tool in _tool_specs(requests[-1])] == ["reme_version"]
