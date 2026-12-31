"""Run the real Codex SDK against a scripted local Responses endpoint."""

import json

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from reme import ReMe


@pytest.fixture
async def codex(tmp_path, monkeypatch):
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

    def make_app(*tool_calls, context=False, model=None, wrappers=None, language="en", components=None, plugins=None):
        calls.extend(tool_calls)
        if model:
            monkeypatch.setenv("LLM_MODEL_NAME", model)
        groups = {}
        selected = ["file-system"]
        if context:
            selected = ["context", *(plugins or ())]
            groups["connector"] = {
                f"local_{name}": {"settings": {"root": str(tmp_path / name)}}
                for name in ("claude", "hermes", "openclaw")
            }
            groups["connector"]["local_codex"] = {
                "settings": {"root": str(tmp_path / "sessions"), "start_at": "beginning"}
            }
        groups["codex_app_server"] = {
            "default": {
                "backend": "sdk",
                "settings": {
                    "api_key": "local-stub",
                    "base_url": str(server.make_url("/v1")),
                    "codex_home": str(tmp_path / ".codex"),
                    "config_overrides": ["features.plugins=false"],
                },
            }
        }
        groups["agent_wrapper"] = {}
        for name, options in (wrappers or {"default": {}}).items():
            settings = {"cwd": str(tmp_path), **options}
            if not context:
                settings["model"] = model or "gpt-5.2"
            groups["agent_wrapper"][name] = {
                "backend": "codex",
                "refs": {"app_server": "default"},
                "settings": settings,
            }
        for group, entries in (components or {}).items():
            for name, options in entries.items():
                options = dict(options)
                binding = {"backend": options.pop("backend")}
                if group == "context_agent" and "agent_wrapper" in options:
                    binding["refs"] = {"agent_wrapper": options.pop("agent_wrapper")}
                groups.setdefault(group, {})[name] = {**binding, "settings": options}
        return ReMe(
            config="default" if context else None,
            plugins=selected,
            workspace={"root": str(tmp_path / "workspace")},
            components=groups,
            timezone="Pacific/Honolulu",
            language=language,
        )

    endpoint = web.Application()
    endpoint.router.add_post("/v1/responses", respond)
    async with TestServer(endpoint) as server:
        monkeypatch.setenv("LLM_API_KEY", "local-stub")
        monkeypatch.setenv("LLM_BASE_URL", str(server.make_url("/v1")))
        yield make_app, requests
