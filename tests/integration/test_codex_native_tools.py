"""Verify the tool declarations the real app-server sends to a loopback model."""

import json

import pytest

from reme import Application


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
async def test_native_tools_are_isolated_across_codex_threads(tmp_path, local_responses):
    """Check native, ReMe-only and empty tool sets on one SDK process."""
    base_url, requests = local_responses
    async with Application(
        workspace_dir=str(tmp_path),
        log_to_file=False,
        service={"backend": "cli"},
        components={
            "codex_app_server": {
                "default": {
                    "backend": "sdk",
                    "api_key": "local-stub",
                    "base_url": base_url,
                    "config_overrides": ["features.plugins=false"],
                }
            },
            "agent_wrapper": {"default": {"backend": "codex", "model": "gpt-6.3-astra"}},
        },
        jobs={
            "reme_probe": {
                "backend": "base",
                "description": "Read the local version",
                "enable_serve": True,
                "parameters": {"type": "object", "properties": {}},
                "steps": [{"backend": "version_step"}],
            }
        },
    ) as app:
        wrapper = app.context.components["agent_wrapper"]["default"]

        async def run(**kwargs):
            result = await wrapper.reply("Say done.", **kwargs)
            assert result["status"] == "completed", result["error"]
            return result["session_id"], list(_tool_specs(requests[-1]))

        session, regular = await run()
        assert [tool["name"] for tool in regular] == ["reme_probe"]
        _, native = await run(native_tools=True)
        native_schema = json.dumps(native)
        assert all(name in native_schema for name in ("exec_command", "apply_patch", "reme_probe"))
        _, resumed = await run(resume=session)
        _, forked = await run(resume=session, fork_session=True)
        assert resumed == forked == regular
        _, empty = await run(job_tools=[])
        assert empty == []
        _, custom_model = await run(model="probe")
        assert [tool["name"] for tool in custom_model] == ["reme_probe"]
