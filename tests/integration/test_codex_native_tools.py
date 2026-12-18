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
    async with asyncio.timeout(60), make_app("file_system", model="gpt-6.3-astra", jobs=["version"]) as app:
        wrapper = app.context.components["agent_wrapper"]["default"]

        async def run(**kwargs):
            result = await wrapper.reply("Say done.", **kwargs)
            assert result["status"] == "completed", result["error"]
            return result["session_id"], list(_tool_specs(requests[-1]))

        session, regular = await run()
        assert [tool["name"] for tool in regular] == ["reme_version"]
        _, native = await run(native_tools=True)
        native_schema = json.dumps(native)
        assert all(name in native_schema for name in ("exec_command", "apply_patch", "reme_version"))
        _, resumed = await run(resume=session)
        _, forked = await run(resume=session, fork_session=True)
        assert resumed == forked == regular
        _, empty = await run(job_tools=[])
        assert empty == []
        _, custom_model = await run(model="probe")
        assert [tool["name"] for tool in custom_model] == ["reme_version"]
