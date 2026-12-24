"""Convert Codex app-server notifications to portable stream chunks."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from .....enumeration import ChunkEnum
from .....schema import StreamChunk, TokenUsage
from .....schema.stream_chunk import stream_status
from ..base import BaseAgentWrapper

if TYPE_CHECKING:
    from openai_codex.types import Notification


def item_chunks(item, *, event="end", session_id=None, turn_id=None) -> list[StreamChunk]:
    """Map one native item to its stream blocks."""
    payload = item.model_dump(mode="json", by_alias=True)
    common = {"event": event, "session_id": session_id, "turn_id": turn_id, "message_id": item.id}
    if item.type == "userMessage":
        return []
    if item.type in {"agentMessage", "plan", "reasoning"}:
        metadata = {
            "native": {key: value for key, value in payload.items() if key not in {"text", "summary", "content"}},
        }
        if item.type == "reasoning":
            return [
                StreamChunk(
                    **common,
                    chunk_type=ChunkEnum.THINK,
                    block_id=f"{item.id}:{kind}:{index}",
                    chunk=text,
                    metadata={**metadata, "kind": f"reasoning_{kind}", "index": index},
                )
                for kind in ("summary", "content")
                for index, text in enumerate(getattr(item, kind, None) or [])
            ]
        return [
            StreamChunk(
                **common,
                chunk_type=ChunkEnum.CONTENT if item.type == "agentMessage" else ChunkEnum.THINK,
                block_id=item.id,
                chunk=item.text,
                metadata={**metadata, "kind": item.type, "phase": payload.get("phase")},
            ),
        ]
    if item.type in {
        "commandExecution",
        "fileChange",
        "mcpToolCall",
        "dynamicToolCall",
        "collabAgentToolCall",
        "webSearch",
        "imageView",
        "imageGeneration",
        "clock",
        "sleep",
    }:
        native_status = getattr(item, "status", None)
        status = (
            stream_status(native_status)
            if native_status is not None
            else "running" if event == "start" else "completed"
        )
        if event == "end":
            if getattr(item, "error", None) or getattr(item, "success", None) is False:
                status = "failed"
            if getattr(item, "exit_code", None) not in {None, 0}:
                status = "failed"
        return [
            StreamChunk(
                **common,
                chunk_type=ChunkEnum.TOOL_CALL if event == "start" else ChunkEnum.TOOL_RESULT,
                block_id=item.id,
                tool_call_id=item.id,
                tool_call_name=getattr(item, "tool", None) or item.type,
                chunk=payload,
                status=status,
            ),
        ]
    return [StreamChunk(**common, chunk_type=ChunkEnum.DATA, block_id=item.id, chunk=payload)]


# pylint: disable=too-many-return-statements
def event_to_chunks(
    event: Notification,
    session_id: str,
    *,
    usage: TokenUsage | None = None,
) -> list[StreamChunk]:
    """Map notifications; usage replaces the cumulative counts for its turn block."""
    method, payload = event.method, event.payload
    make_chunk = partial(BaseAgentWrapper._chunk, session_id=session_id, turn_id=getattr(payload, "turn_id", None))
    if method == "turn/started":
        return [
            BaseAgentWrapper._chunk(
                ChunkEnum.REPLY_START,
                event="start",
                session_id=session_id,
                turn_id=payload.turn.id,
                status="running",
                metadata={"turn_id": payload.turn.id},
            ),
        ]
    if method == "item/agentMessage/delta":
        return [
            make_chunk(
                ChunkEnum.CONTENT,
                block_id=payload.item_id,
                message_id=payload.item_id,
                chunk=payload.delta,
            ),
        ]
    if method in {"item/reasoning/summaryTextDelta", "item/reasoning/textDelta", "item/plan/delta"}:
        kind = {"item/reasoning/summaryTextDelta": "summary", "item/reasoning/textDelta": "content"}.get(method)
        index = getattr(payload, "summary_index" if kind == "summary" else "content_index", 0)
        return [
            make_chunk(
                ChunkEnum.THINK,
                block_id=f"{payload.item_id}:{kind}:{index}" if kind else payload.item_id,
                message_id=payload.item_id,
                chunk=payload.delta,
                metadata={"kind": f"reasoning_{kind}" if kind else "plan", "index": index},
            ),
        ]
    if method in {"item/commandExecution/outputDelta", "item/fileChange/outputDelta"}:
        return [
            make_chunk(
                ChunkEnum.TOOL_RESULT,
                block_id=payload.item_id,
                tool_call_id=payload.item_id,
                chunk=payload.delta,
                status="running",
            ),
        ]
    if method == "item/mcpToolCall/progress":
        return [
            make_chunk(
                ChunkEnum.TOOL_RESULT,
                block_id=payload.item_id,
                tool_call_id=payload.item_id,
                chunk=payload.message,
                status="running",
            ),
        ]
    if method in {"item/autoApprovalReview/started", "item/autoApprovalReview/completed"}:
        action = BaseAgentWrapper._serialize(payload.action)
        review = BaseAgentWrapper._serialize(payload.review)
        review_id = payload.review_id
        target_item_id = getattr(payload, "target_item_id", None)
        status = "started" if method.endswith("/started") else "completed"
        decision_source = BaseAgentWrapper._serialize(getattr(payload, "decision_source", None))
        return [
            make_chunk(
                ChunkEnum.APPROVAL,
                block_id=target_item_id or review_id,
                tool_call_id=target_item_id,
                chunk=action,
                event="start" if status == "started" else "end",
                status="running" if status == "started" else stream_status((review or {}).get("status")),
                metadata={
                    "review_id": review_id,
                    "status": status,
                    "review": review,
                    "decision_source": decision_source,
                    "turn_id": payload.turn_id,
                },
            ),
        ]
    if method in {"item/started", "item/completed"}:
        return item_chunks(
            payload.item.root,
            event="start" if method == "item/started" else "end",
            session_id=session_id,
            turn_id=payload.turn_id,
        )
    if method == "thread/tokenUsage/updated":
        if usage is None:
            return []
        return [
            make_chunk(
                ChunkEnum.USAGE,
                block_id=f"usage:{payload.turn_id}",
                chunk=usage.model_dump(),
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                metadata={
                    "usage": usage.model_dump(),
                    "native": BaseAgentWrapper._serialize(getattr(payload, "token_usage", None)),
                },
                event="end",
            ),
        ]
    if method == "error":
        return [
            make_chunk(
                ChunkEnum.ERROR,
                chunk=payload.error.message,
                metadata={"will_retry": payload.will_retry, "native": BaseAgentWrapper._serialize(payload.error)},
            ),
        ]
    if method == "turn/completed":
        turn = payload.turn
        chunks = [
            chunk
            for item in getattr(turn, "items", [])
            for chunk in item_chunks(getattr(item, "root", item), session_id=session_id, turn_id=turn.id)
        ]
        if turn.error:
            chunks.append(make_chunk(ChunkEnum.ERROR, chunk=turn.error.message))
        chunks.append(
            BaseAgentWrapper._chunk(
                ChunkEnum.REPLY_END,
                event="end",
                session_id=session_id,
                turn_id=turn.id,
                status=stream_status(turn.status),
                metadata={
                    "turn_id": turn.id,
                    "status": turn.status.value,
                    "duration_ms": turn.duration_ms,
                },
            ),
        )
        return chunks
    diagnostic = method.startswith("hook/") or not getattr(payload, "turn_id", None)
    return [
        make_chunk(
            ChunkEnum.DATA,
            block_id=getattr(payload, "item_id", None),
            chunk=BaseAgentWrapper._serialize(payload),
            metadata={"codex_method": method, **({"visibility": "diagnostic"} if diagnostic else {})},
        ),
    ]
