"""Exercise one workspace preview through JSON and the MCP consumers."""

import base64
from io import BytesIO
import json
from types import SimpleNamespace

import httpx
import pytest
from agentscope.formatter import AnthropicChatFormatter
from agentscope.message import DataBlock, TextBlock, ToolCallBlock
from agentscope.model import ChatResponse
from agentscope.tool import Toolkit
from fastmcp.client import StreamableHttpTransport
from mcp.types import CallToolRequestParams, ImageContent
from PIL import Image

from claude_agent_sdk import create_sdk_mcp_server
from reme import Application
from reme.components.agent_wrapper import AsAgentWrapper, CcAgentWrapper
from reme.components.client.mcp_client import MCPClient
from reme.config import resolve_app_config


@pytest.mark.asyncio
async def test_workspace_image_reaches_json_mcp_and_agents(tmp_path):
    app = Application(
        **resolve_app_config(
            config="reme_shell", workspace_dir=str(tmp_path), enable_logo=False, log_to_file=False, log_config=False
        )
    )
    path = "resource/screen.bin"
    (tmp_path / "resource").mkdir(exist_ok=True)
    Image.new("RGB", (2304, 864)).save(tmp_path / path, format="PNG")
    args = {"path": path}
    async with app:
        job = app.context.jobs["reme_view_image"]
        service = app.context.service
        answer = (await job(**args)).answer
        prefix, data = answer["image_url"].split(",", 1)
        assert prefix == "data:image/png;base64"
        image = ImageContent(mime_type="image/png", data=data)
        with Image.open(BytesIO(base64.b64decode(data, validate=True))) as preview:
            assert preview.size == (answer["width"], answer["height"]) == (2048, 768)

        # Embedded agents can use managed loopback without starting a public HTTP listener.
        wrapper = AsAgentWrapper(app_context=app.context, as_llm="")
        narrow = {"job_tools": [job.name], "injected_job_kwargs": {"_allowed_paths": ["digest"]}}
        allowed = {"job_tools": [job.name], "injected_job_kwargs": {"_allowed_paths": [path]}}
        async with wrapper._job_mcp(allowed) as client, wrapper._job_mcp(narrow) as restricted:
            (tool,) = await client.list_tools()
            assert tool.name == "mcp__reme_jobs__reme_view_image"
            as_result = await tool(**args)
            (block,) = as_result.content
            assert isinstance(block, DataBlock)
            assert (block.source.media_type, block.source.data) == ("image/png", data)
            forbidden = await (await restricted.get_tool(job.name))(**args)
            assert forbidden.state.value == "error"
            assert (
                "permission" in forbidden.content[0].text.lower() or "authorized" in forbidden.content[0].text.lower()
            )
            transport = StreamableHttpTransport(client.mcp_config.url, headers=client.mcp_config.headers)
            async with MCPClient(transport=transport) as scoped:
                assert (await scoped.call_tool_result(job.name, args)).content == [image]

        class PreviewModel:
            model = "offline-preview-test"
            context_size = 100000
            formatter = AnthropicChatFormatter()

            def __init__(self):
                self.calls = []

            async def count_tokens(self, *_args, **_kwargs):
                return 10

            async def __call__(self, **kwargs):
                self.calls.append(kwargs)
                content = TextBlock(text="final answer")
                if len(self.calls) == 1:
                    content = ToolCallBlock(
                        id="preview", name="mcp__reme_jobs__reme_view_image", input=json.dumps(args)
                    )
                return ChatResponse(content=[content], is_last=True)

        model = PreviewModel()
        wrapper.as_llm = SimpleNamespace(model=model)
        reply = await wrapper.reply("View the preview", toolkit=Toolkit(), **allowed)
        assert reply["status"] == "completed", reply["error"]
        messages = await AnthropicChatFormatter().format(model.calls[1]["messages"])
        outputs = [block for message in messages for block in message["content"] if block["type"] == "tool_result"]
        assert outputs[0]["content"] == [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}}
        ]
        assert not app.context.jobs_mcp.scopes

        service.build_service(app, api_token="")
        service.add_jobs(app)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=service.service), base_url="http://localhost"
        ) as http:
            envelope = (await http.post("/reme_view_image", json=args)).json()
        assert envelope["success"]
        assert envelope["answer"] == answer
        assert envelope["metadata"]["file_system"] == {"width": 2048, "height": 768}

        async with MCPClient(transport=service.mcp_server) as public:
            result = await public.call_tool_result(job.name, args)
            assert not result.is_error and result.structured_content is None
            assert result.content == [image]
            (tmp_path / "resource/invalid.png").write_text("invalid image")
            for invalid in ("resource/invalid.png", "resource/missing.png", "../outside.png"):
                failed = await public.call_tool_result(job.name, {"path": invalid})
                assert failed.is_error and failed.content[0].type == "text"

        claude = CcAgentWrapper._make_tool(job, injected_job_kwargs={"_allowed_paths": [path]})
        server = create_sdk_mcp_server("reme", tools=[claude])["instance"]
        handler = server.get_request_handler("tools/call").handler
        claude_result = await handler(None, CallToolRequestParams(name=job.name, arguments=args))
        assert not claude_result.is_error and claude_result.content == [image]
