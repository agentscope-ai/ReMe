"""Wire-level AgentScope contracts for mixed hosted and local tool turns."""

import json

import pytest
from aiohttp import web
from aiohttp.test_utils import RawTestServer
from agentscope.message import AssistantMsg, UserMsg

from reme import Application
from reme.components.as_llm import AnthropicAsLLM
from reme.config import resolve_app_config


def _demo_app(protocol, endpoint, workspace):
    """Run the search wrapper and its local add job against the test provider."""
    cfg = resolve_app_config(config="demo", workspace_dir=str(workspace), log_config=False)
    provider = cfg["components"]["as_llm"]["default"]
    provider.update(
        backend=protocol,
        stream=False,
        credential={"api_key": "fixture", "base_url": endpoint},
    )
    provider["parameters"]["max_tokens"] = 1024
    cfg["jobs"] = {"add": cfg["jobs"]["add"]}
    cfg["components"] = {
        "as_llm": {"default": provider},
        "agent_wrapper": {"as": cfg["components"]["agent_wrapper"]["as"]},
    }
    cfg.update(service={"backend": "cli"}, enable_logo=False, log_to_console=False, log_to_file=False)
    return Application(**cfg)


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["openai_response", "anthropic"])
async def test_search_and_local_tool_in_same_inference_survive_session_reload(protocol, tmp_path):
    """Check exact replay of citations, search and local calls with per-turn effort."""
    url = "https://www.python.org/"
    citation = {"type": "url_citation", "url": url, "title": "Python", "start_index": 0, "end_index": 6}
    if protocol == "openai_response":
        blocks = [
            {
                "type": "web_search_call",
                "id": "ws_1",
                "status": "completed",
                "action": {"type": "search", "query": "Python", "sources": [{"type": "url", "url": url}]},
            },
            {
                "type": "message",
                "id": "msg_1",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "Python", "annotations": [citation]}],
            },
            {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "local_1",
                "name": "add",
                "arguments": '{"a":21,"b":21}',
            },
        ]
    else:
        blocks = [
            {"type": "server_tool_use", "id": "srv_1", "name": "web_search", "input": {"query": "Python"}},
            {
                "type": "web_search_tool_result",
                "tool_use_id": "srv_1",
                "content": [
                    {"type": "web_search_result", "url": url, "title": "Python", "encrypted_content": "opaque"},
                ],
            },
            {
                "type": "text",
                "text": "Python",
                "citations": [
                    {
                        "type": "web_search_result_location",
                        "cited_text": "Python",
                        "encrypted_index": "idx",
                        "title": "Python",
                        "url": url,
                    },
                ],
            },
            {"type": "tool_use", "id": "local_1", "name": "add", "input": {"a": 21, "b": 21}},
        ]
    requests = []

    async def upstream(request):
        body = await request.json()
        requests.append(body)
        first = len(requests) == 1
        if protocol == "openai_response":
            output = (
                blocks
                if first
                else [
                    {
                        "type": "message",
                        "role": "assistant",
                        "id": "msg_end",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "42", "annotations": []}],
                    },
                ]
            )
            response = {
                "id": "resp_1",
                "object": "response",
                "status": "completed",
                "output": output,
                "usage": {"input_tokens": 12, "output_tokens": 3, "total_tokens": 15},
            }
        else:
            response = {
                "type": "message",
                "id": "msg_1",
                "role": "assistant",
                "model": "fixture",
                "content": blocks if first else [{"type": "text", "text": "42"}],
                "stop_reason": "tool_use" if first else "end_turn",
                "usage": {"input_tokens": 12, "output_tokens": 3},
            }
        return web.json_response(response)

    async with (
        RawTestServer(upstream, host="127.0.0.1") as server,
        _demo_app(protocol, str(server.make_url("/")), tmp_path) as app,
    ):
        wrapper = app.context.components["agent_wrapper"]["as"]
        first = await wrapper.reply("Search and add", effort="xhigh")
        assert first["status"] == "completed", first["error"]
        assert [
            (e["chunk_type"], e["tool_call_id"]) for e in first["events"] if e["tool_call_name"] == "web_search"
        ] == [("tool_call", blocks[0]["id"]), ("tool_result", blocks[0]["id"])]
        second = await wrapper.reply("What was the result?", resume=first["session_id"], effort="low")
        assert second["status"] == "completed" and second["result"] == "42"
        assert len(requests) == 3
        for body in requests[1:]:
            if protocol == "openai_response":
                items = body["input"]
                start = items.index(blocks[0])
                assert items[start : start + len(blocks)] == blocks
                assert items[start + len(blocks)]["type"] == "function_call_output"
            else:
                items = body["messages"]
                start = items.index({"role": "assistant", "content": blocks})
                assert items[start + 1]["content"][0]["type"] == "tool_result"
        key = "reasoning" if protocol == "openai_response" else "output_config"
        assert [body[key]["effort"] for body in requests] == ["xhigh", "xhigh", "low"]
        assert wrapper.as_llm.model.parameters.reasoning_effort is None


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_anthropic_pause_turn_replays_text_before_search_results(stream):
    """A paused inference must continue even when the provider has only sent text so far."""
    content = [{"type": "text", "text": "Searching"}]
    message = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "fixture",
        "content": content,
        "stop_reason": "pause_turn",
        "usage": {"input_tokens": 2, "output_tokens": 1},
    }

    async def upstream(_):
        if not stream:
            return web.json_response(message)
        events = [
            {"type": "message_start", "message": {**message, "content": [], "stop_reason": None}},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Searching"}},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "pause_turn"}, "usage": {"output_tokens": 1}},
            {"type": "message_stop"},
        ]
        body = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events)
        return web.Response(content_type="text/event-stream", text=body)

    async with (
        RawTestServer(upstream, host="127.0.0.1") as server,
        AnthropicAsLLM(
            model="fixture",
            credential={"api_key": "fixture", "base_url": str(server.make_url("/"))},
            stream=stream,
        ) as provider,
    ):
        model = provider.model.for_turn(["web_search"], None)
        query = UserMsg(name="user", content="Search")
        result = await model([query])
        if stream:
            chunks = [chunk async for chunk in result]
            result = chunks[-1]
        assert [block.type for block in result.content] == ["thinking"]
        assistant = AssistantMsg(name="assistant", content=result.content)
        assert (await model.formatter.format([query, assistant]))[-1] == {"role": "assistant", "content": content}


def test_proactive_as_scopes_workspace_tools_and_reasoning():
    """Enable the proactive tools only on the opted-in wrapper and pin role defaults."""
    cfg = resolve_app_config(config="proactive_as", log_config=False)["components"]
    wrapper = cfg["agent_wrapper"]["default"]
    assert wrapper["sandbox"] == "full-access" and wrapper["builtin_tools"] == "all"
    assert wrapper["context_config"] == {"trigger_ratio": 0.6, "reserve_ratio": 0.1}
    assert cfg["agent_runtime"]["Remy"]["effort"] == "xhigh"
    assert all(runtime["effort"] == "low" for name, runtime in cfg["agent_runtime"].items() if name != "Remy")
    assert cfg["agent_manager"]["default"]["runtime_defaults"]["effort"] == "low"
    default = resolve_app_config(config="default", log_config=False)["components"]
    assert not default["agent_wrapper"]["default"].get("builtin_tools")
    assert not default["agent_wrapper"]["default"].get("tools")
