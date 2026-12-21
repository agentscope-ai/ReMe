"""Run the real Codex SDK against a scripted local Responses endpoint."""

import json

import pytest_asyncio
from aiohttp import web
from aiohttp.test_utils import TestServer

from reme import Application
from reme.config import resolve_app_config


@pytest_asyncio.fixture
async def codex(tmp_path):
    requests = []
    calls = []

    async def respond(request):
        requests.append(await request.json())
        index = len(requests)
        if index <= len(calls):
            name, arguments = calls[index - 1]
            item = dict(type="function_call", name=name, call_id=f"call-{index}", arguments=json.dumps(arguments))
        else:
            item = dict(
                type="message", id=f"msg-{index}", role="assistant", content=[{"type": "output_text", "text": "Done"}]
            )
        response_id = f"resp-{index}"
        events = [
            ("response.created", {"response": {"id": response_id}}),
            ("response.output_item.done", {"output_index": 0, "item": item}),
            ("response.completed", {"response": {"id": response_id, "status": "completed", "output": [item]}}),
        ]
        data = "".join(f"event: {kind}\ndata: {json.dumps({'type': kind, **body})}\n\n" for kind, body in events)
        return web.Response(text=data, content_type="text/event-stream")

    def make_app(preset, *tool_calls, model="gpt-5.2", jobs=None, wrappers=None, language=""):
        calls.extend(tool_calls)
        workspace = tmp_path / "workspace"
        config = resolve_app_config(
            config=preset, workspace_dir=str(workspace), language=language, log_config=False, log_to_file=False
        )
        if jobs is not None:
            config["jobs"] = {key: config["jobs"][key] for key in jobs}
        groups = config["components"]
        if preset == "default":
            groups["connector"]["local_codex"].update(root=str(tmp_path / "sessions"), start_at="beginning")
            groups["connector"]["local_claude"]["root"] = str(tmp_path / "claude")
        groups["codex_app_server"] = {
            "default": {
                "backend": "sdk",
                "api_key": "local-stub",
                "base_url": str(server.make_url("/v1")),
                "codex_home": str(tmp_path / ".codex"),
                "config_overrides": ["features.plugins=false"],
            }
        }
        groups["agent_wrapper"] = {
            name: {"backend": "codex", "model": model, "cwd": str(tmp_path), **options}
            for name, options in (wrappers or {"default": {}}).items()
        }
        app = Application(**config)
        app.context.schedule_cron = False
        return app

    endpoint = web.Application()
    endpoint.router.add_post("/v1/responses", respond)
    async with TestServer(endpoint) as server:
        yield make_app, requests
