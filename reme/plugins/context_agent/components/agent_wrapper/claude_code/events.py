"""Normalize Claude SDK events and completed message blocks."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from reme.plugins.context_agent.schema.chunk_enum import ChunkEnum
from reme.plugins.context_agent.schema.stream_chunk import StreamChunk
from reme.plugins.context_agent.schema.token_usage import TokenUsage

if TYPE_CHECKING:
    from claude_agent_sdk import AssistantMessage, ResultMessage, UserMessage


@dataclass(frozen=True)
class BlockState:
    """Metadata needed to correlate one streamed content block."""

    block_id: str | None
    block_type: str
    tool_name: str | None


def usage_from_message(usage: dict[str, Any] | None) -> TokenUsage | None:
    """Keep an explicit zero distinct from missing input and output counters."""
    if not usage:
        return None
    counters = {key: usage[key] for key in TokenUsage.model_fields if usage.get(key) is not None}
    return TokenUsage.from_provider(counters) if counters else None


# pylint: disable=too-many-return-statements
def raw_event_to_chunk(
    raw: dict,
    *,
    block_states: dict[int, BlockState],
    message_id: str | None = None,
) -> StreamChunk:
    """Normalize model-message and block events, retaining unknown payloads."""
    event_type = raw.get("type", "")
    common = {"message_id": message_id, "chunk": None}
    if event_type in {"message_start", "message_stop"}:
        if event_type == "message_start":
            block_states.clear()
        return StreamChunk(
            chunk_type=ChunkEnum.DATA,
            **common,
            event="start" if event_type == "message_start" else "end",
            block_id=f"message:{message_id}",
            metadata={"kind": "message", "visibility": "diagnostic"},
        )
    if event_type == "message_delta":
        usage = usage_from_message(raw.get("usage"))
        metadata = {"stop_reason": raw.get("delta", {}).get("stop_reason")}
        if usage is None:
            return StreamChunk(
                chunk_type=ChunkEnum.DATA, **common, event="end", metadata={**metadata, "visibility": "diagnostic"}
            )
        return StreamChunk.from_usage(usage, message_id=message_id, metadata=metadata)

    index = raw.get("index", 0)
    block = raw.get("content_block", {})
    if event_type == "content_block_start":
        operation = "start"
        state = BlockState(
            block.get("id") or f"{message_id or 'message'}:{index}",
            block.get("type", ""),
            block.get("name"),
        )
        block_states[index] = state
    elif event_type == "content_block_delta":
        operation = "delta"
        state = block_states.get(index)
    elif event_type == "content_block_stop":
        operation = "end"
        state = block_states.pop(index, None)
    else:
        operation = state = None

    if state is not None:
        common.update(event=operation, block_id=state.block_id)
        delta = raw.get("delta", {})
        if operation == "delta" and delta.get("type") not in {
            "text_delta",
            "thinking_delta",
            "input_json_delta",
        }:
            return StreamChunk(
                chunk_type=ChunkEnum.DATA, **{**common, "chunk": raw}, metadata={"visibility": "diagnostic"}
            )
        if state.block_type == "text":
            common["chunk"] = delta.get("text") if operation == "delta" else block.get("text")
            return StreamChunk(chunk_type=ChunkEnum.CONTENT, **common)
        if state.block_type == "thinking":
            common["chunk"] = delta.get("thinking") if operation == "delta" else block.get("thinking")
            return StreamChunk(chunk_type=ChunkEnum.THINK, **common)
        if state.block_type in {"tool_use", "server_tool_use"}:
            common["chunk"] = delta.get("partial_json") if operation == "delta" else block.get("input") or None
            return StreamChunk(
                chunk_type=ChunkEnum.TOOL_CALL,
                **common,
                tool_call_id=state.block_id,
                tool_call_name=state.tool_name,
            )
    common.update(chunk=raw, event="end")
    return StreamChunk(chunk_type=ChunkEnum.DATA, **common, metadata={"visibility": "diagnostic"})


def message_content_to_chunks(
    msg: "AssistantMessage | UserMessage",
    *,
    visible_tool_call_ids: set[str],
    message_id: str,
) -> list[StreamChunk]:
    """Use completed SDK blocks as authoritative snapshots, including tool results."""
    from claude_agent_sdk import (
        AssistantMessage,
        ServerToolResultBlock,
        ServerToolUseBlock,
        TextBlock,
        ThinkingBlock,
        ToolResultBlock,
        ToolUseBlock,
    )

    chunks: list[StreamChunk] = []
    if isinstance(msg.content, str):
        return chunks
    assistant = isinstance(msg, AssistantMessage)
    for index, block in enumerate(msg.content):
        common = {
            "message_id": message_id,
            "event": "end",
            "block_id": f"{message_id}:{index}",
        }
        if assistant and isinstance(block, (TextBlock, ThinkingBlock)):
            thinking = isinstance(block, ThinkingBlock)
            chunks.append(
                StreamChunk(
                    chunk_type=ChunkEnum.THINK if thinking else ChunkEnum.CONTENT,
                    **common,
                    chunk=block.thinking if thinking else block.text,
                ),
            )
        elif assistant and isinstance(block, (ToolUseBlock, ServerToolUseBlock)):
            common["block_id"] = block.id
            chunks.append(
                StreamChunk(
                    chunk_type=ChunkEnum.TOOL_CALL,
                    **common,
                    tool_call_id=block.id,
                    tool_call_name=block.name,
                    chunk=block.input,
                ),
            )
            visible_tool_call_ids.add(block.id)
        elif isinstance(block, (ToolResultBlock, ServerToolResultBlock)):
            if block.tool_use_id not in visible_tool_call_ids:
                continue
            common["block_id"] = block.tool_use_id
            payload = {"tool_use_id": block.tool_use_id, "content": block.content}
            if isinstance(block, ToolResultBlock):
                payload["is_error"] = block.is_error
            elif isinstance(block.content, dict) and block.content.get("type") == "advisor_tool_result_error":
                payload["is_error"] = True
            chunks.append(
                StreamChunk(
                    chunk_type=ChunkEnum.TOOL_RESULT,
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


def result_message_to_chunks(msg: "ResultMessage", usage: TokenUsage | None) -> list[StreamChunk]:
    """Convert the SDK terminal result into usage and error chunks."""
    chunks = []
    if usage is not None:
        chunks.append(
            StreamChunk.from_usage(
                usage,
                metadata={
                    "duration_ms": msg.duration_ms,
                    "duration_api_ms": msg.duration_api_ms,
                    "stop_reason": msg.stop_reason,
                    "num_turns": msg.num_turns,
                    "total_cost_usd": msg.total_cost_usd,
                },
            )
        )
    if msg.is_error:
        chunks.append(
            StreamChunk(
                chunk_type=ChunkEnum.ERROR,
                chunk=result_error_text(msg),
                metadata={"api_error_status": msg.api_error_status},
            ),
        )
    return chunks
