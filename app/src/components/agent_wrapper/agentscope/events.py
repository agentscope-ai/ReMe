"""Translate native AgentScope events into replayable chunks."""

from typing import Any

from agentscope.event import EventBase, EventType

from ....schema.agent import AgentChunk, ChunkEnum, stream_status

# Each SDK block event has exactly one operation and at most one payload field.
_BLOCK_EVENTS = {
    EventType.TEXT_BLOCK_START: (ChunkEnum.CONTENT, "start", None),
    EventType.TEXT_BLOCK_DELTA: (ChunkEnum.CONTENT, "delta", "delta"),
    EventType.TEXT_BLOCK_END: (ChunkEnum.CONTENT, "end", "text"),
    EventType.THINKING_BLOCK_START: (ChunkEnum.THINK, "start", None),
    EventType.THINKING_BLOCK_DELTA: (ChunkEnum.THINK, "delta", "delta"),
    EventType.THINKING_BLOCK_END: (ChunkEnum.THINK, "end", None),
    EventType.DATA_BLOCK_START: (ChunkEnum.DATA, "start", None),
    EventType.DATA_BLOCK_DELTA: (ChunkEnum.DATA, "delta", "data"),
    EventType.DATA_BLOCK_END: (ChunkEnum.DATA, "end", None),
    EventType.TOOL_CALL_START: (ChunkEnum.TOOL_CALL, "start", None),
    EventType.TOOL_CALL_DELTA: (ChunkEnum.TOOL_CALL, "delta", "delta"),
    EventType.TOOL_CALL_END: (ChunkEnum.TOOL_CALL, "end", None),
    EventType.TOOL_RESULT_START: (ChunkEnum.TOOL_RESULT, "start", None),
    EventType.TOOL_RESULT_TEXT_DELTA: (ChunkEnum.TOOL_RESULT, "delta", "delta"),
    EventType.TOOL_RESULT_DATA_DELTA: (ChunkEnum.TOOL_RESULT, "delta", "data"),
    EventType.TOOL_RESULT_END: (ChunkEnum.TOOL_RESULT, "end", None),
}
_DATA_EVENTS = {
    EventType.HINT_BLOCK,
    EventType.USER_CONFIRM_RESULT,
    EventType.USER_INTERRUPT,
    EventType.EXTERNAL_EXECUTION_RESULT,
    EventType.CUSTOM,
}


def event_to_chunk(event: EventBase) -> AgentChunk:
    """Project the native event once, keeping its complete payload for replay."""
    native = event.model_dump(mode="json")
    kind = native["type"]
    reply_id = native.get("reply_id")
    common = {"turn_id": reply_id, "message_id": reply_id, "metadata": {"native": native}}
    if block := _BLOCK_EVENTS.get(kind):
        chunk_type, operation, field = block
        value = native.get(field) if field else None
        if url := native.get("url"):
            value = {"url": url}
        return AgentChunk(
            chunk_type=chunk_type,
            **common,
            event=operation,
            chunk=value,
            block_id=native.get("block_id"),
            tool_call_id=native.get("tool_call_id"),
            tool_call_name=native.get("tool_call_name"),
            media_type=native.get("media_type"),
            status=stream_status(native.get("state")),
        )
    if kind == EventType.REPLY_START:
        return AgentChunk(
            chunk_type=ChunkEnum.REPLY_START,
            **common,
            event="start",
            chunk=None,
            session_id=native["session_id"],
            status="running",
        )
    if kind == EventType.MODEL_CALL_START:
        return AgentChunk(chunk_type=ChunkEnum.USAGE, **common, event="start", chunk=None)
    approval = kind in (EventType.REQUIRE_USER_CONFIRM, EventType.REQUIRE_EXTERNAL_EXECUTION)
    if not approval and kind not in _DATA_EVENTS:
        common["metadata"]["visibility"] = "diagnostic"
        return AgentChunk(chunk_type=ChunkEnum.DATA, **common, event="end", chunk=None)
    return AgentChunk(
        chunk_type=ChunkEnum.APPROVAL if approval else ChunkEnum.DATA,
        **common,
        event="end",
        chunk=native,
        status="waiting" if approval else None,
    )


def search_chunks(events, session_id, turn_id):
    while events:
        kind, identifier, native = events.popleft()
        action = native.get("action") or {"type": "search", **native.get("input", {})}
        content = native.get("content", action.get("sources", []))
        failed = native.get("status") == "failed" or (
            isinstance(content, dict) and content.get("type") == "web_search_tool_result_error"
        )
        if isinstance(content, list):
            content = [{k: v for k, v in row.items() if k != "encrypted_content"} for row in content]
        payload: dict[str, Any] = {"type": "webSearch"}
        if native.get("type") != "web_search_tool_result":
            payload["action"] = action
        if kind == "result":
            payload["result"] = content
        yield AgentChunk(
            chunk_type=ChunkEnum.TOOL_CALL if kind == "call" else ChunkEnum.TOOL_RESULT,
            event="start" if kind == "call" else "end",
            session_id=session_id,
            turn_id=turn_id,
            message_id=turn_id,
            tool_call_id=identifier,
            tool_call_name="web_search",
            status="running" if kind == "call" else "failed" if failed else "completed",
            chunk=payload,
            metadata={"native": native},
        )
