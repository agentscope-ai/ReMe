"""Preserve hosted search across AgentScope 2.0 model calls and persisted sessions."""

import json
from collections import deque
from contextlib import aclosing
from copy import copy
from dataclasses import dataclass, field
from typing import cast
from urllib.parse import urlsplit

from agentscope.formatter import FormatterBase
from agentscope.message import ThinkingBlock, UserMsg
from agentscope.model import AnthropicChatModel, ChatModelBase, ChatResponse, OpenAIResponseModel
from pydantic import BaseModel

_SEARCH_BLOCK_TYPES = {"web_search_call", "server_tool_use", "web_search_tool_result"}


class SearchFormatter:
    """Replay the provider's ordered output for inferences containing hosted search."""

    def __init__(self, native, protocol, *, bailian=False):
        self.native = native
        self.protocol = protocol
        self.bailian = bailian

    def __getattr__(self, name):
        return getattr(self.native, name)

    async def format(self, messages):
        """Use the native formatter for all blocks outside a captured model response."""
        items = []
        pending = []
        for msg in messages:
            if msg.role != "assistant" or not any(
                getattr(block, "search_protocol", None) == self.protocol for block in msg.get_content_blocks()
            ):
                pending.append(msg)
                continue
            blocks = []
            for block in msg.get_content_blocks():
                if getattr(block, "search_protocol", None) != self.protocol:
                    blocks.append(block)
                    continue
                covered = set(block.search_block_ids)
                retained = [part for part in blocks if part.id not in covered]
                if retained:
                    pending.append(msg.model_copy(update={"content": retained}))
                if pending:
                    items.extend(await self.native.format(pending))
                pending, blocks = [], []
                if self.protocol == "responses":
                    items.extend(block.search_output)
                elif block.search_output:
                    items.append({"role": "assistant", "content": block.search_output})
            if blocks:
                pending.append(msg.model_copy(update={"content": blocks}))
        if pending:
            items.extend(await self.native.format(pending))
        if self.bailian:
            from ..anthropic_relay.bailian import bailian_search_system

            if items and items[0].get("role") == "system":
                items[0]["content"] = bailian_search_system(items[0]["content"])
            else:
                items.insert(0, {"role": "system", "content": bailian_search_system(None)})
        return items


class ObservedStream:
    """Inspect SDK events while preserving the native stream's request and cleanup."""

    def __init__(self, stream, observe):
        self.stream = stream
        self.observe = observe

    async def __aenter__(self):
        await self.stream.__aenter__()
        return self

    async def __aexit__(self, *exc):
        return await self.stream.__aexit__(*exc)

    async def __aiter__(self):
        async for event in self.stream:
            self.observe(event)
            yield event

    def __getattr__(self, name):
        return getattr(self.stream, name)


@dataclass
class _SearchCapture:
    seen: set = field(default_factory=set)
    output: list = field(default_factory=list)
    pause: bool = False


class SearchModelMixin(ChatModelBase):
    """Bind options per turn and capture provider state per inference."""

    protocol = ""
    formatter: FormatterBase | SearchFormatter
    parameters: BaseModel
    search_tool = {}
    search_enabled = False
    search_events: deque | None = None
    _capture: _SearchCapture | None = None

    def for_turn(self, tools, effort):
        """Share the component-owned client and isolate each agent's generation settings."""
        if set(tools) - {"web_search"}:
            raise ValueError(f"Unsupported AgentScope hosted tools: {tools}")
        model = copy(self)
        model.search_enabled = "web_search" in tools
        model.search_events = deque()
        model.formatter = SearchFormatter(self.formatter, self.protocol)
        if effort is not None:
            params = self.parameters.model_dump()
            params.update(reasoning_effort=effort, thinking_enable=True)
            if self.protocol == "anthropic":
                disabled = effort == "none"
                params.update(
                    thinking_mode="disabled" if disabled else "adaptive",
                    reasoning_effort=None if disabled else effort,
                )
            model.parameters = self.Parameters(**params)
        return model

    async def count_tokens(self, messages, tools=None):
        """Include hosted results in AgentScope's normal context budget."""
        extra = []
        for msg in messages:
            for block in msg.get_content_blocks("thinking"):
                if getattr(block, "search_protocol", None) == self.protocol:
                    extra.extend(
                        item for item in getattr(block, "search_output", ()) if item["type"] in _SEARCH_BLOCK_TYPES
                    )
        if extra:
            messages = [*messages, UserMsg(name="search", content=json.dumps(extra, ensure_ascii=False))]
        return await super().count_tokens(messages, tools)

    async def __call__(self, messages, tools=None, tool_choice=None, **kwargs):
        # The SDK calls _call_api directly for structured output and compaction.
        if not self.search_enabled or (tool_choice and (tool_choice.mode != "auto" or tool_choice.tools)):
            return await super().__call__(messages, tools, tool_choice, **kwargs)
        call = copy(self)
        call._capture = _SearchCapture()
        if self.protocol == "responses":
            kwargs.setdefault("include", ["web_search_call.action.sources"])
        elif (
            isinstance(self, AnthropicChatModel)
            and urlsplit(str(self.client.base_url)).hostname == "dashscope.aliyuncs.com"
        ):
            assert isinstance(self.formatter, SearchFormatter)
            call.formatter = SearchFormatter(self.formatter.native, self.protocol, bailian=True)
        result = await super(SearchModelMixin, call).__call__(messages, tools, tool_choice, **kwargs)
        remember = call._remember
        if isinstance(result, ChatResponse):
            remember(result)
            return result

        async def stream():
            async with aclosing(result):
                async for chunk in result:
                    if chunk.is_last:
                        remember(chunk)
                    yield chunk

        return stream()

    def _include_search(self, schemas, choice):
        if self._capture is not None:
            schemas = [*(schemas or []), self.search_tool]
        return schemas, choice

    def _remember(self, result):
        assert self._capture is not None
        output = self._capture.output
        if self._capture.pause:
            # A thinking-only inference continues through AgentScope's bounded ReAct loop.
            result.content = []
        elif not output:
            return
        result.content.append(
            ThinkingBlock.model_validate(
                {
                    "thinking": "",
                    "search_protocol": self.protocol,
                    "search_block_ids": [block.id for block in result.content],
                    "search_output": output,
                }
            ),
        )

    def _event(self, kind, identifier, payload):
        assert self._capture is not None and self.search_events is not None
        key = (kind, identifier)
        if identifier and key not in self._capture.seen:
            self._capture.seen.add(key)
            self.search_events.append((kind, identifier, payload))

    def _output(self, blocks, *, pause=False):
        if not pause and not any(block.type in _SEARCH_BLOCK_TYPES for block in blocks):
            return
        output = [block.model_dump(mode="json", exclude_none=True, exclude_unset=True) for block in blocks]
        assert self._capture is not None
        self._capture.output = output
        self._capture.pause = pause
        for item in output:
            self._report(item)

    def _report(self, item, *, started=False):
        kind = item.get("type")
        if kind == "web_search_call":
            self._event("call", item.get("id"), item)
            if not started:
                self._event("result", item.get("id"), item)
        elif kind == "server_tool_use" and item.get("name") == "web_search":
            self._event("call", item.get("id"), item)
        elif kind == "web_search_tool_result":
            self._event("result", item.get("tool_use_id"), item)


class ResponsesSearchModel(SearchModelMixin, OpenAIResponseModel):
    """OpenAI Responses with optional native web_search."""

    protocol = "responses"
    search_tool = {"type": "web_search"}

    def _format_tools(self, tools, tool_choice):
        return self._include_search(*super()._format_tools(tools, tool_choice))

    def _parse_completion_response(self, start_datetime, response):
        if self._capture is not None:
            self._output(response.output)
        return super()._parse_completion_response(start_datetime, response)

    async def _parse_stream_response(self, start_datetime, response):
        def observe(event):
            if event.type in {"response.output_item.added", "response.output_item.done"}:
                if event.item.type == "web_search_call":
                    self._report(event.item.model_dump(exclude_none=True), started=event.type.endswith("added"))
            elif event.type == "response.completed":
                self._output(event.response.output)

        if self._capture is not None:
            from openai import AsyncStream

            response = cast(AsyncStream, ObservedStream(response, observe))
        async with aclosing(super()._parse_stream_response(start_datetime, response)) as stream:
            async for chunk in stream:
                yield chunk


class AnthropicSearchModel(SearchModelMixin, AnthropicChatModel):
    """Anthropic Messages with optional server tool use and encrypted search results."""

    protocol = "anthropic"
    search_tool = {"type": "web_search_20250305", "name": "web_search"}

    def _format_tools(self, tools, tool_choice):
        return self._include_search(*super()._format_tools(tools, tool_choice))

    async def _parse_anthropic_completion_response(self, start_datetime, response):
        if self._capture is not None:
            self._output(response.content, pause=response.stop_reason == "pause_turn")
        return await super()._parse_anthropic_completion_response(start_datetime, response)

    async def _parse_anthropic_stream_completion_response(self, start_datetime, response):
        from anthropic import NOT_GIVEN, AsyncStream
        from anthropic.lib.streaming import AsyncMessageStream

        def observe(event):
            if event.type == "content_block_stop":
                self._report(event.content_block.model_dump(exclude_none=True))
            elif event.type == "message_stop":
                self._output(event.message.content, pause=event.message.stop_reason == "pause_turn")

        if self._capture is not None:
            # The provider parser consumes the stream protocol, including context management.
            events = AsyncMessageStream(response, output_format=NOT_GIVEN)
            response = cast(AsyncStream, ObservedStream(events, observe))
        async with aclosing(super()._parse_anthropic_stream_completion_response(start_datetime, response)) as stream:
            async for chunk in stream:
                yield chunk
