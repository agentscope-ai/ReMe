"""Normalize Claude SDK events and completed message blocks."""

import json
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

from .....enumeration import ChunkEnum
from .....schema import StreamChunk, TokenUsage
from ..base import BaseAgentWrapper

if TYPE_CHECKING:
    from claude_agent_sdk import AssistantMessage, ResultMessage, UserMessage


@dataclass(frozen=True)
class BlockState:
    """Metadata needed to correlate one streamed content block."""

    block_id: str | None
    block_type: str
    tool_name: str | None


def usage_from_message(usage: dict[str, Any] | None) -> TokenUsage:
    """Normalize Claude CLI's input/output usage."""
    return TokenUsage.from_provider(usage or {})


# pylint: disable=too-many-return-statements
def raw_event_to_chunk(
    raw: dict,
    session_id: str | None = None,
    block_states: dict[int, BlockState] | None = None,
    message_id: str | None = None,
) -> StreamChunk:
    """Normalize model-message and block events, retaining unknown payloads."""
    event_type = raw.get("type", "")
    common = {"session_id": session_id, "message_id": message_id, "chunk": None}
    if event_type in {"message_start", "message_stop"}:
        if event_type == "message_start" and block_states is not None:
            block_states.clear()
        return BaseAgentWrapper._chunk(
            ChunkEnum.DATA,
            **common,
            event="start" if event_type == "message_start" else "end",
            block_id=f"message:{message_id}",
            metadata={"kind": "message", "visibility": "diagnostic", "native": raw},
        )
    if event_type == "message_delta":
        usage = usage_from_message(raw.get("usage"))
        common["chunk"] = usage.model_dump()
        return BaseAgentWrapper._chunk(
            ChunkEnum.USAGE,
            **common,
            event="end",
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            metadata={
                "stop_reason": raw.get("delta", {}).get("stop_reason"),
                "usage": usage.model_dump(),
                "native": raw,
            },
        )

    index = raw.get("index", 0)
    block = raw.get("content_block", {})
    if event_type == "content_block_start":
        state = BlockState(
            block.get("id") or f"{message_id or 'message'}:{index}",
            block.get("type", ""),
            block.get("name"),
        )
        if block_states is not None:
            block_states[index] = state
    else:
        state = block_states.get(index) if block_states is not None else None
    if event_type == "content_block_stop" and block_states is not None:
        block_states.pop(index, None)
    operation = {"content_block_start": "start", "content_block_delta": "delta", "content_block_stop": "end"}.get(
        event_type,
    )
    if state is not None and operation:
        common.update(event=operation, block_id=state.block_id)
        delta = raw.get("delta", {})
        if event_type == "content_block_delta" and delta.get("type") not in {
            "text_delta",
            "thinking_delta",
            "input_json_delta",
        }:
            return BaseAgentWrapper._chunk(
                ChunkEnum.DATA, **{**common, "chunk": raw}, metadata={"visibility": "diagnostic"}
            )
        metadata = {
            "native": {key: value for key, value in block.items() if key not in {"text", "thinking", "input"}},
        }
        if state.block_type == "text":
            common["chunk"] = delta.get("text") if operation == "delta" else block.get("text")
            return BaseAgentWrapper._chunk(ChunkEnum.CONTENT, **common, metadata=metadata)
        if state.block_type == "thinking":
            common["chunk"] = delta.get("thinking") if operation == "delta" else block.get("thinking")
            return BaseAgentWrapper._chunk(ChunkEnum.THINK, **common, metadata=metadata)
        if state.block_type in {"tool_use", "server_tool_use"}:
            common["chunk"] = delta.get("partial_json") if operation == "delta" else block.get("input") or None
            return BaseAgentWrapper._chunk(
                ChunkEnum.TOOL_CALL,
                **common,
                tool_call_id=state.block_id,
                tool_call_name=state.tool_name,
                metadata=metadata,
            )
    common.update(chunk=raw, event="end")
    return BaseAgentWrapper._chunk(ChunkEnum.DATA, **common, metadata={"visibility": "diagnostic"})


def message_content_to_chunks(
    msg: "AssistantMessage | UserMessage",
    session_id: str | None = None,
    visible_tool_call_ids: set[str] | None = None,
    include_text: bool = False,
    message_id: str | None = None,
    block_offset: int = 0,
) -> list[StreamChunk]:
    """Use completed SDK blocks as authoritative snapshots, including tool results."""
    from claude_agent_sdk import (
        ServerToolResultBlock,
        ServerToolUseBlock,
        TextBlock,
        ThinkingBlock,
        ToolResultBlock,
        ToolUseBlock,
    )

    chunks: list[StreamChunk] = []
    content = getattr(msg, "content", None)
    if isinstance(content, str):
        if include_text:
            chunks.append(
                BaseAgentWrapper._chunk(
                    ChunkEnum.CONTENT,
                    session_id=session_id,
                    message_id=message_id,
                    block_id=f"{message_id}:0",
                    event="end",
                    chunk=content,
                ),
            )
        return chunks
    for index, block in enumerate(content or [], start=block_offset):
        common = {
            "session_id": session_id,
            "message_id": message_id,
            "event": "end",
            "block_id": f"{message_id or 'message'}:{index}",
        }
        if include_text and isinstance(block, (TextBlock, ThinkingBlock)):
            thinking = isinstance(block, ThinkingBlock)
            chunks.append(
                BaseAgentWrapper._chunk(
                    ChunkEnum.THINK if thinking else ChunkEnum.CONTENT,
                    **common,
                    chunk=block.thinking if thinking else block.text,
                    metadata={"native": {"signature": block.signature}} if thinking else {},
                ),
            )
        elif include_text and isinstance(block, (ToolUseBlock, ServerToolUseBlock)):
            common["block_id"] = block.id
            chunks.append(
                BaseAgentWrapper._chunk(
                    ChunkEnum.TOOL_CALL,
                    **common,
                    tool_call_id=block.id,
                    tool_call_name=block.name,
                    chunk=block.input,
                ),
            )
            if visible_tool_call_ids is not None:
                visible_tool_call_ids.add(block.id)
        elif isinstance(block, (ToolResultBlock, ServerToolResultBlock)):
            if visible_tool_call_ids is not None and block.tool_use_id not in visible_tool_call_ids:
                continue
            common["block_id"] = block.tool_use_id
            payload = {"tool_use_id": block.tool_use_id, "content": block.content}
            if isinstance(block, ToolResultBlock):
                payload["is_error"] = block.is_error
            chunks.append(
                BaseAgentWrapper._chunk(
                    ChunkEnum.TOOL_RESULT,
                    **common,
                    tool_call_id=block.tool_use_id,
                    chunk=payload,
                    status="failed" if payload.get("is_error") else "completed",
                ),
            )
    return chunks


def result_error_text(msg: "ResultMessage") -> str:
    """Return the error text used by both the SDK and unified chunks."""
    return "; ".join(msg.errors or []) or msg.result or str(msg.subtype)


def result_message_to_chunks(msg: "ResultMessage") -> list[StreamChunk]:
    """Convert the SDK terminal result into usage and error chunks."""
    session_id = msg.session_id or ""
    usage = msg.usage or {}
    normalized = usage_from_message(usage)
    chunks = [
        BaseAgentWrapper._chunk(
            ChunkEnum.USAGE,
            session_id=session_id,
            chunk=json.dumps(normalized.model_dump()),
            input_tokens=normalized.input_tokens,
            output_tokens=normalized.output_tokens,
            metadata={
                "usage": normalized.model_dump(),
                "duration_ms": msg.duration_ms,
                "duration_api_ms": msg.duration_api_ms,
                "stop_reason": msg.stop_reason,
                "num_turns": msg.num_turns,
                "total_cost_usd": msg.total_cost_usd,
                "model_usage": msg.model_usage,
                "permission_denials": msg.permission_denials,
                "deferred_tool_use": (asdict(msg.deferred_tool_use) if msg.deferred_tool_use else None),
                "api_error_status": msg.api_error_status,
                "native": BaseAgentWrapper._serialize(msg),
            },
        ),
    ]
    if msg.is_error:
        chunks.append(
            BaseAgentWrapper._chunk(
                ChunkEnum.ERROR,
                session_id=session_id,
                chunk=result_error_text(msg),
                metadata={"api_error_status": msg.api_error_status},
            ),
        )
    return chunks
