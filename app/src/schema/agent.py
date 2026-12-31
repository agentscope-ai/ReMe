"""Native agent events, replies, and token usage."""

from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import aclosing
from copy import deepcopy
from enum import Enum
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    TypeAdapter,
    ValidationError,
    computed_field,
    model_validator,
)
from typing_extensions import TypedDict

__all__ = [
    "AgentChunk",
    "AgentOutcome",
    "AgentReply",
    "AgentReplyStatus",
    "ChunkEnum",
    "StreamStatus",
    "TokenUsage",
    "collect_reply",
    "replay_reply",
    "reply_outcome",
    "stream_status",
]


class TokenUsage(BaseModel):
    """Portable token usage reported for one completed agent invocation.

    Only the provider's top-level input and output counters are retained.
    Provider-specific cache and reasoning breakdowns are intentionally
    excluded, so values may not share identical billing semantics across
    providers. ``total_tokens`` is always their derived sum.
    """

    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)

    @computed_field
    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @classmethod
    def from_provider(cls, usage: Any) -> "TokenUsage":
        """Read the same counters from native SDK objects and JSON records."""
        return cls.model_validate(usage, from_attributes=True)

    @classmethod
    def combine(cls, usages: list["TokenUsage"]) -> "TokenUsage":
        """Combine completed model calls into one full-invocation usage."""
        return cls(
            input_tokens=sum(item.input_tokens for item in usages),
            output_tokens=sum(item.output_tokens for item in usages),
        )


class ChunkEnum(str, Enum):
    """Enumeration of possible chunk categories for stream processing.

    Covers AgentScope, Claude Code SDK, and Codex streaming protocols:

    AgentScope events -> ChunkEnum mapping:
        ReplyStartEvent          -> REPLY_START
        ReplyEndEvent            -> REPLY_END
        TextBlockStart/Delta/End -> CONTENT
        ThinkingBlockStart/Delta/End -> THINK
        DataBlockStart/Delta/End -> DATA
        ToolCallStart/Delta/End  -> TOOL_CALL
        ToolResultStart/TextDelta/DataDelta/End -> TOOL_RESULT
        ModelCallEndEvent        -> USAGE

    Claude Code SDK events -> ChunkEnum mapping:
        message_start/stop -> DATA (model-message boundaries)
        message_delta   -> USAGE
        content_block_start/delta/stop (text)      -> CONTENT
        content_block_start/delta/stop (thinking)  -> THINK
        content_block_start/delta/stop (tool_use)  -> TOOL_CALL
        ToolResultBlock -> TOOL_RESULT
        ResultMessage   -> USAGE + REPLY_END
        ResultMessage.is_error -> ERROR

    Codex app-server notifications follow the same lifecycle categories;
    thread ids are session ids and item ids correlate tool calls/results.
    """

    # Lifecycle markers
    REPLY_START = "reply_start"
    REPLY_END = "reply_end"

    # Content types
    THINK = "think"
    CONTENT = "content"
    DATA = "data"

    # Tool interaction
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    APPROVAL = "approval"

    # Metadata & terminal
    USAGE = "usage"
    ERROR = "error"
    DONE = "done"


StreamStatus = Literal["running", "completed", "failed", "interrupted", "waiting"]


_PROVIDER_STATUSES: dict[str, StreamStatus] = {
    "inProgress": "running",
    "running": "running",
    "started": "running",
    "completed": "completed",
    "success": "completed",
    "succeeded": "completed",
    "approved": "completed",
    "error": "failed",
    "failed": "failed",
    "declined": "failed",
    "denied": "failed",
    "timedOut": "failed",
    "exceed_max_iters": "failed",
    "interrupted": "interrupted",
    "cancelled": "interrupted",
    "aborted": "interrupted",
    "waiting": "waiting",
}


def stream_status(value: str | None) -> StreamStatus | None:
    """Normalize serialized provider states, leaving unknown values unset."""
    return _PROVIDER_STATUSES.get(value) if value is not None else None


class AgentChunk(BaseModel):
    """Backend-independent display event, with provider extras in metadata.

    ``start`` creates a block, ``delta`` appends content, and ``end`` settles it.
    A non-null start/end payload is a complete snapshot replacing accumulated
    content; null means no content update (an empty string is a valid snapshot).
    Simple text producers use the default ``delta`` operation.

    Reply markers delimit one agent invocation, including its tool/model loop.
    DONE closes the transport and does not imply success. IDs correlate a
    session, invocation (turn), model message, content block, and tool call.
    ``reply_end.chunk`` carries the complete outcome (excluding its event trace).
    ``metadata.native`` preserves complete provider events; ``metadata.kind``
    distinguishes plans, reasoning summaries, and other display subtypes.
    """

    model_config = ConfigDict(extra="forbid")

    chunk_type: ChunkEnum = Field(default=ChunkEnum.CONTENT, description="Type of chunk content")
    event: Literal["start", "delta", "end"] = Field(default="delta", description="Block update operation")
    chunk: JsonValue = Field(default="", description="Delta or complete start/end snapshot")
    status: StreamStatus | None = Field(default=None, description="Normalized execution state")

    session_id: str | None = Field(default=None, description="Session identifier")
    turn_id: str | None = Field(default=None, description="Agent invocation identifier")
    message_id: str | None = Field(default=None, description="Model message identifier")
    block_id: str | None = Field(default=None, description="Content block identifier")
    tool_call_id: str | None = Field(default=None, description="Tool call identifier")
    tool_call_name: str | None = Field(default=None, description="Tool call name")
    media_type: str | None = Field(default=None, description="MIME type for data blocks")
    input_tokens: int | None = Field(default=None, description="Prompt tokens consumed")
    output_tokens: int | None = Field(default=None, description="Completion tokens generated")

    metadata: dict[str, Any] = Field(default_factory=dict, description="Chunk metadata")

    @classmethod
    def from_usage(cls, usage: TokenUsage, **kwargs) -> "AgentChunk":
        """Publish a complete JSON usage snapshot for any provider."""
        return cls(
            chunk_type=ChunkEnum.USAGE,
            event="end",
            chunk=usage.model_dump(),
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            **kwargs,
        )

    @model_validator(mode="after")
    def validate_terminal(self):
        if self.chunk_type == ChunkEnum.DONE and self.chunk not in ("", None):
            raise ValueError("Send content before the DONE marker")
        return self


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


def reply_outcome(chunk: AgentChunk) -> AgentOutcome:
    """Read the terminal payload shared by streaming clients and reply collection."""
    try:
        outcome = _OUTCOME.validate_python(chunk.chunk, strict=True, extra="forbid")
    except ValidationError:
        raise ValueError("Expected a complete reply_end outcome") from None
    if chunk.event != "end" or outcome["status"] != chunk.status or outcome["session_id"] != chunk.session_id:
        raise ValueError("Expected a reply_end outcome matching the event")
    return outcome


async def collect_reply(
    stream: AsyncGenerator[AgentChunk, None],
    on_chunk: Callable[[AgentChunk], Awaitable[Any]] | None = None,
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


async def replay_reply(reply: AgentReply) -> AsyncGenerator[AgentChunk, None]:
    """Replay fresh chunks in their original order, including native metadata."""
    for event in reply["events"]:
        yield AgentChunk.model_validate(deepcopy(event))
