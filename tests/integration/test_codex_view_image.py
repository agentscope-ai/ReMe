"""Trace a workspace preview through native Codex to its next model request."""

import asyncio
import base64

import pytest
from PIL import Image

from reme import Application
from reme.config import resolve_app_config


@pytest.mark.asyncio
async def test_codex_sends_dynamic_tool_image_to_model(tmp_path, local_responses, tool_calls):
    base_url, requests = local_responses
    name = "reme_view_image"
    path = "remefs://resource/preview.png"
    native_path = tmp_path / "resource/preview.png"
    tool_calls[1] = (name, {"path": path})
    config = resolve_app_config(
        config="file_system", workspace_dir=str(tmp_path), service={"backend": "cli"}, log_config=False
    )
    config["components"].update(
        codex_app_server={
            "default": {
                "backend": "sdk",
                "api_key": "local-stub",
                "base_url": base_url,
                "codex_home": str(tmp_path / ".codex"),
            }
        },
        agent_wrapper={"default": {"backend": "codex", "model": "gpt-5.2", "cwd": str(tmp_path)}},
    )
    async with asyncio.timeout(60), Application(**config) as app:
        Image.new("RGB", (8, 5), "green").save(native_path)
        wrapper = app.context.components["agent_wrapper"]["default"]
        result = await wrapper.reply(
            "View the preview.", job_tools=[name], injected_job_kwargs={"_allowed_paths": ["resource/preview.png"]}
        )
        assert result["status"] == "completed", result["error"]
    (output,) = (item["output"] for item in requests[1]["input"] if item["type"] == "function_call_output")
    (image,) = (block for block in output if block["type"] == "input_image")
    assert image["image_url"] == "data:image/png;base64," + base64.b64encode(native_path.read_bytes()).decode()
