"""Convert serialized Codex notifications to portable stream chunks."""

from __future__ import annotations

from functools import partial

from .....enumeration import ChunkEnum
from .....schema import StreamChunk, TokenUsage
from .....schema.stream_chunk import stream_status


def item_chunks(item: dict, *, event="end", session_id=None, turn_id=None) -> list[StreamChunk]:
    """Map one serialized thread item to its stream blocks."""
    item_type, item_id = item["type"], item["id"]
    if item_type == "userMessage":
        return []
    common = {"event": event, "session_id": session_id, "turn_id": turn_id, "message_id": item_id}
    if item_type == "reasoning":
        return [
            StreamChunk(
                **common,
                chunk_type=ChunkEnum.THINK,
                block_id=f"{item_id}:{kind}:{index}",
                chunk=text,
                metadata={"kind": f"reasoning_{kind}", "index": index},
            )
            for kind in ("summary", "content")
            for index, text in enumerate(item[kind] or [])
        ]
    if item_type in {"agentMessage", "plan"}:
        return [
            StreamChunk(
                **common,
                chunk_type=ChunkEnum.CONTENT if item_type == "agentMessage" else ChunkEnum.THINK,
                block_id=item_id,
                chunk=item["text"],
                metadata={"kind": item_type, "phase": item.get("phase")},
            ),
        ]
    if item_type in {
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
        status = (
            stream_status(item["status"])
            if item.get("status") is not None
            else ("running" if event == "start" else "completed")
        )
        if event == "end" and (
            item.get("error") or item.get("success") is False or item.get("exitCode") not in {None, 0}
        ):
            status = "failed"
        return [
            StreamChunk(
                **common,
                chunk_type=ChunkEnum.TOOL_CALL if event == "start" else ChunkEnum.TOOL_RESULT,
                block_id=item_id,
                tool_call_id=item_id,
                tool_call_name=item.get("tool") or item_type,
                chunk=item,
                status=status,
            ),
        ]
    return [StreamChunk(**common, chunk_type=ChunkEnum.DATA, block_id=item_id, chunk=item)]


# pylint: disable=too-many-return-statements
def event_to_chunks(
    event: dict,
    session_id: str,
    *,
    usage: TokenUsage | None = None,
) -> list[StreamChunk]:
    """Build display blocks from the same JSON notification retained by the wrapper."""
    method, payload = event["method"], event["payload"]
    turn_id, item_id = payload.get("turnId"), payload.get("itemId")
    make_chunk = partial(StreamChunk, session_id=session_id, turn_id=turn_id)
    if method == "turn/started":
        turn_id = payload["turn"]["id"]
        return [
            make_chunk(
                chunk_type=ChunkEnum.REPLY_START,
                event="start",
                turn_id=turn_id,
                status="running",
                metadata={"turn_id": turn_id},
            ),
        ]
    if method == "item/agentMessage/delta":
        return [
            make_chunk(chunk_type=ChunkEnum.CONTENT, block_id=item_id, message_id=item_id, chunk=payload["delta"]),
        ]
    if method in {"item/reasoning/summaryTextDelta", "item/reasoning/textDelta", "item/plan/delta"}:
        kind = {"item/reasoning/summaryTextDelta": "summary", "item/reasoning/textDelta": "content"}.get(method)
        index = payload[f"{kind}Index"] if kind else 0
        return [
            make_chunk(
                chunk_type=ChunkEnum.THINK,
                block_id=f"{item_id}:{kind}:{index}" if kind else item_id,
                message_id=item_id,
                chunk=payload["delta"],
                metadata={"kind": f"reasoning_{kind}" if kind else "plan", "index": index},
            ),
        ]
    if method in {"item/commandExecution/outputDelta", "item/fileChange/outputDelta", "item/mcpToolCall/progress"}:
        return [
            make_chunk(
                chunk_type=ChunkEnum.TOOL_RESULT,
                block_id=item_id,
                tool_call_id=item_id,
                chunk=payload["message"] if method == "item/mcpToolCall/progress" else payload["delta"],
                status="running",
            ),
        ]
    if method in {"item/autoApprovalReview/started", "item/autoApprovalReview/completed"}:
        review, review_id = payload["review"], payload["reviewId"]
        target_item_id = payload.get("targetItemId")
        started = method.endswith("/started")
        return [
            make_chunk(
                chunk_type=ChunkEnum.APPROVAL,
                block_id=target_item_id or review_id,
                tool_call_id=target_item_id,
                chunk=payload["action"],
                event="start" if started else "end",
                status="running" if started else stream_status(review["status"]),
                metadata={
                    "review_id": review_id,
                    "status": "started" if started else "completed",
                    "review": review.copy(),
                    "decision_source": payload.get("decisionSource"),
                    "turn_id": turn_id,
                },
            ),
        ]
    if method in {"item/started", "item/completed"}:
        return item_chunks(
            payload["item"],
            event="start" if method == "item/started" else "end",
            session_id=session_id,
            turn_id=turn_id,
        )
    if method == "thread/tokenUsage/updated":
        if usage is None:
            return []
        return [StreamChunk.from_usage(usage, session_id=session_id, turn_id=turn_id, block_id=f"usage:{turn_id}")]
    if method == "error":
        return [
            make_chunk(
                chunk_type=ChunkEnum.ERROR,
                chunk=payload["error"]["message"],
                metadata={"will_retry": payload["willRetry"]},
            ),
        ]
    if method == "turn/completed":
        turn = payload["turn"]
        chunks = [
            chunk for item in turn["items"] for chunk in item_chunks(item, session_id=session_id, turn_id=turn["id"])
        ]
        if turn["error"]:
            chunks.append(make_chunk(chunk_type=ChunkEnum.ERROR, chunk=turn["error"]["message"]))
        chunks.append(
            make_chunk(
                chunk_type=ChunkEnum.REPLY_END,
                event="end",
                turn_id=turn["id"],
                status=stream_status(turn["status"]),
                metadata={"turn_id": turn["id"], "status": turn["status"], "duration_ms": turn["durationMs"]},
            ),
        )
        return chunks
    diagnostic = method.startswith("hook/") or not turn_id
    return [
        make_chunk(
            chunk_type=ChunkEnum.DATA,
            block_id=item_id,
            chunk=payload,
            metadata={"codex_method": method, **({"visibility": "diagnostic"} if diagnostic else {})},
        ),
    ]
