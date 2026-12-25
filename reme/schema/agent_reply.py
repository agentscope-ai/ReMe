"""Agent outcomes and lossless collection/replay of their event stream."""

from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import aclosing
from copy import deepcopy
from typing import Any, Literal

from pydantic import TypeAdapter, ValidationError
from typing_extensions import TypedDict

from .stream_chunk import StreamChunk
from ..enumeration import ChunkEnum

AgentReplyStatus = Literal["completed", "failed", "interrupted", "waiting"]


class AgentOutcome(TypedDict):
    """The terminal result of one invocation.

    ``result`` is final reply text; ``usage`` covers this invocation only.
    ``raw`` contains JSON-serializable native results, including provider
    usage details and termination reasons omitted from the portable fields.
    """

    session_id: str
    result: str
    structured_output: Any
    usage: dict[str, int] | None
    status: AgentReplyStatus
    error: str | None
    raw: dict[str, Any]


class AgentReply(AgentOutcome):
    """An outcome plus the complete, ordered JSON event trace."""

    events: list[dict[str, Any]]


_OUTCOME = TypeAdapter(AgentOutcome)


def reply_outcome(chunk: StreamChunk) -> AgentOutcome:
    """Read the terminal payload shared by streaming clients and reply collection."""
    try:
        outcome = _OUTCOME.validate_python(chunk.chunk, strict=True, extra="forbid")
    except ValidationError:
        raise ValueError("Expected a complete reply_end outcome") from None
    if chunk.event != "end" or outcome["status"] != chunk.status or outcome["session_id"] != chunk.session_id:
        raise ValueError("Expected a reply_end outcome matching the event")
    return outcome


async def collect_reply(
    stream: AsyncGenerator[StreamChunk, None],
    on_chunk: Callable[[StreamChunk], Awaitable[Any]] | None = None,
) -> AgentReply:
    """Attach the ordered event trace to the single reply_end outcome."""
    events = []
    outcome = None
    done = False
    async with aclosing(stream):
        async for chunk in stream:
            if chunk.chunk_type == ChunkEnum.DONE:
                if outcome is None or done:
                    raise ValueError("DONE may occur only once after reply_end")
                done = True
            elif outcome is not None:
                raise ValueError("Expected exactly one reply_end, followed only by an optional DONE")
            elif chunk.chunk_type == ChunkEnum.REPLY_END:
                outcome = deepcopy(reply_outcome(chunk))
            events.append(chunk.model_dump(mode="json"))
            if on_chunk is not None:
                await on_chunk(chunk)
    if outcome is None:
        raise ValueError("Agent stream ended without a reply_end outcome")
    return AgentReply(**outcome, events=events)


async def replay_reply(reply: AgentReply) -> AsyncGenerator[StreamChunk, None]:
    """Replay fresh chunks in their original order, including native metadata."""
    for event in reply["events"]:
        yield StreamChunk.model_validate(deepcopy(event))
