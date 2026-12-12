"""Opt-in Bailian acceptance through the actual AgentScope agent, tools and session store."""

import os
import random
import re
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from PIL import Image, ImageDraw

from reme import Application
from reme.config import parse_env_file, resolve_app_config

pytestmark = pytest.mark.skipif(os.getenv("REME_AS_INTEGRATION") != "1", reason="requires Bailian credentials")


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["openai_response", "anthropic"])
async def test_bailian_search_resume_and_workspace_image(protocol, tmp_path, monkeypatch):
    """Exercise a resumed search, local job and native Read against each Bailian endpoint."""
    env_path = Path(__file__).resolve().parents[2] / ".env"
    env = {**(parse_env_file(env_path) if env_path.is_file() else {}), **os.environ}
    api_key = env.get("DASHSCOPE_API_KEY")
    assert api_key, "DASHSCOPE_API_KEY is required"
    cfg = resolve_app_config(config="default", workspace_dir=str(tmp_path), log_config=False)
    provider = cfg["components"]["as_llm"]["default"]
    endpoint = "compatible-mode/v1" if protocol == "openai_response" else "apps/anthropic"
    provider.update(
        backend=protocol,
        credential={"api_key": api_key, "base_url": f"https://dashscope.aliyuncs.com/{endpoint}"},
    )
    cfg["jobs"] = {"version": cfg["jobs"]["version"]}
    cfg["components"] = {
        "as_llm": {"default": provider},
        "agent_wrapper": {
            "as": {
                "backend": "agentscope",
                "as_llm": "default",
                "job_tools": ["version"],
                "tools": ["web_search"],
                "builtin_tools": ["read"],
            }
        },
    }
    cfg.update(service={"backend": "cli"}, enable_logo=False, log_to_console=False, log_to_file=False)
    async with Application(**cfg) as app:
        wrapper = app.context.components["agent_wrapper"]["as"]
        requests = []
        model = wrapper.as_llm.model
        resource = model.client.responses if protocol == "openai_response" else model.client.messages
        create = resource.create

        async def observe(**kwargs):
            requests.append(kwargs)
            return await create(**kwargs)

        monkeypatch.setattr(resource, "create", observe)
        first = await wrapper.reply("Use web_search to find the official python.org homepage. Return its URL.")
        assert first["status"] == "completed", first["error"]
        assert any(event["tool_call_name"] == "web_search" for event in first["events"])
        requests.clear()
        second = await wrapper.reply(
            "Using the preceding search result, repeat the URL. Also call version and include the ReMe version.",
            resume=first["session_id"],
        )
        assert second["status"] == "completed", second["error"]
        from reme._version import __version__

        assert __version__ in second["result"]
        urls = re.findall(r"https?://[^\s<>()\[\]]+", second["result"])
        assert any(urlsplit(url.rstrip(".,")).hostname in {"python.org", "www.python.org"} for url in urls)
        assert any(event["tool_call_name"] == "version" for event in second["events"])
        if protocol == "openai_response":
            assert any(item.get("type") == "web_search_call" for item in requests[0]["input"])
        else:
            blocks = [b for m in requests[0]["messages"] for b in m["content"] if isinstance(b, dict)]
            assert {"server_tool_use", "web_search_tool_result"} <= {b["type"] for b in blocks}

        picture = Image.frombytes("RGB", (1000, 900), random.Random(23).randbytes(2700000))
        ImageDraw.Draw(picture).ellipse((200, 150, 800, 750), fill="red")
        path = tmp_path / "sample.png"
        picture.save(path)
        assert path.stat().st_size > 1024**2
        requests.clear()
        vision = await wrapper.reply(
            f"Use Read on {path}. What geometric shape and color are in the center? Answer in English.",
        )
        assert vision["status"] == "completed", vision["error"]
        assert any(event["tool_call_name"].lower() == "read" for event in vision["events"] if event["tool_call_name"])
        assert "red" in vision["result"].lower() and "circle" in vision["result"].lower()
