"""Trace a workspace preview through native Codex to its next model request."""

import asyncio
import base64

import pytest

PNG_3X2 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAMAAAACCAIAAAASFvFNAAAAEElEQVR4nGMQaPgHQQxwFgBXyAlV9mmW3QAAAABJRU5ErkJggg=="
)


@pytest.mark.asyncio
async def test_codex_sends_dynamic_tool_image_to_model(tmp_path, codex):
    make_app, requests = codex
    app = make_app(
        "file_system",
        ("reme_view_image", {"path": "remefs://resource/preview.png"}),
        wrappers={"default": {"job_tools": ["view_image"]}},
    )
    async with asyncio.timeout(60), app:
        (tmp_path / "workspace/resource/preview.png").write_bytes(PNG_3X2)
        wrapper = app.context.components["agent_wrapper"]["default"]
        result = await wrapper.reply(
            "View the preview.",
            injected_job_kwargs={"_allowed_paths": ["resource/preview.png"]},
        )
        assert result["status"] == "completed", result["error"]
    (output,) = (item["output"] for item in requests[1]["input"] if item["type"] == "function_call_output")
    (image,) = (block for block in output if block["type"] == "input_image")
    assert image["image_url"] == "data:image/png;base64," + base64.b64encode(PNG_3X2).decode()
