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
        if index <= len(calls) and calls[index - 1] is not None:
            name, arguments = calls[index - 1]
            item = dict(type="function_call", name=name, call_id=f"call-{index}", arguments=json.dumps(arguments))
        else:
            item = dict(
                type="message", id=f"msg-{index}", role="assistant", content=[{"type": "output_text", "text": "Done"}]
            )
        response_id = f"resp-{index}"
        response = {
            "id": response_id,
            "status": "completed",
            "output": [item],
            "usage": {"input_tokens": 7, "output_tokens": 3, "total_tokens": 10},
        }
        events = [
            ("response.created", {"response": {"id": response_id}}),
            ("response.output_item.done", {"output_index": 0, "item": item}),
            ("response.completed", {"response": response}),
        ]
        data = "".join(f"event: {kind}\ndata: {json.dumps({'type': kind, **body})}\n\n" for kind, body in events)
        return web.Response(text=data, content_type="text/event-stream")

    def make_app(preset, *tool_calls, model=None, jobs=None, wrappers=None, language="", components=None, plugins=None):
        calls.extend(tool_calls)
        workspace = tmp_path / "workspace"
        env = {"LLM_API_KEY": "local-stub", "LLM_BASE_URL": str(server.make_url("/v1"))}
        if model:
            env["LLM_MODEL_NAME"] = model
        config = resolve_app_config(
            config=preset,
            _environment=env,
            workspace_dir=str(workspace),
            language=language,
            log_config=False,
            log_to_file=False,
        )
        if plugins is not None:
            config["plugins"] = plugins
        if jobs is not None:
            config["jobs"] = {key: config["jobs"][key] for key in jobs}
        groups = config["components"]
        for group, entries in (components or {}).items():
            groups.setdefault(group, {}).update(entries)
        if preset == "default":
            groups["connector"]["local_codex"].update(root=str(tmp_path / "sessions"), start_at="beginning")
            groups["connector"]["local_claude"]["root"] = str(tmp_path / "claude")
        else:
            groups["codex_app_server"] = {
                "default": {"backend": "sdk", "api_key": env["LLM_API_KEY"], "base_url": env["LLM_BASE_URL"]}
            }
            groups["agent_wrapper"] = {"default": {"backend": "codex", "model": model or "gpt-5.2"}}
        sdk = groups["codex_app_server"]["default"]
        sdk["codex_home"] = str(tmp_path / ".codex")
        sdk.setdefault("config_overrides", []).append("features.plugins=false")
        base = groups["agent_wrapper"]["default"]
        groups["agent_wrapper"] = {
            name: {**base, "cwd": str(tmp_path), **options} for name, options in (wrappers or {"default": {}}).items()
        }
        app = Application(**config)
        app.context.schedule_cron = False
        return app

    endpoint = web.Application()
    endpoint.router.add_post("/v1/responses", respond)
    async with TestServer(endpoint) as server:
        yield make_app, requests
