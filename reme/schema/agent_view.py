"""Read-only Agent workspaces and current conversation subscription contracts."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..constants import CHAT_AGENT_NAME
from .proactive_runtime import AgentName, AgentType, RequestId
from .agent_activity import ActivityPhase, ActivitySource
from .agent_message import AgentMessage, ClientModel
from .proactive_agent import ProactiveRuntimeSettings


class AgentView(ProactiveRuntimeSettings):
    """A visible identity; paths refer to original workspace files, never copies."""

    model_config = ConfigDict(extra="forbid")

    agent_name: AgentName
    agent_type: AgentType
    status: Literal["active", "idle", "not_loaded", "error"] = "idle"
    session_id: str | None = None
    run_id: str | None = None
    memory_path: str | None = None
    task_path: str | None = None
    directory: str
    pending_events: int = 0
    in_flight_events: int = 0
    last_started_at: str | None = None
    last_completed_at: str | None = None
    next_trigger_at: str | None = None
    retry_at: str | None = None
    waiting_reason: str | None = None
    waiting_until: str | None = None
    error: str | None = None


class AgentRequest(BaseModel):
    """Resolve a conversation by application identity rather than a native thread ID."""

    model_config = ConfigDict(extra="forbid")

    agent_name: AgentName = CHAT_AGENT_NAME


class AgentSessionRequest(AgentRequest):
    """Read a task conversation by committed run, or select its latest on entry."""

    run_id: RequestId | None = None

    @model_validator(mode="after")
    def validate_run(self):
        """Keep task run identifiers out of Remy requests."""
        if self.agent_name == CHAT_AGENT_NAME and self.run_id is not None:
            raise ValueError("run_id is only valid for task conversations")
        return self


class CreateChatSessionRequest(BaseModel):
    """Rotate the named unreadable session once across clients, or start fresh explicitly."""

    model_config = ConfigDict(extra="forbid")

    expected_session_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,128}$")


class CancelAgentTurnRequest(AgentRequest):
    """Stop the foreground execution identified by this client-generated ID."""

    request_id: RequestId


class AskAgentRequest(AgentRequest):
    """A user message continues Chat or a specific task run."""

    run_id: RequestId | None = None
    query: str = Field(min_length=1, max_length=100000)
    request_id: RequestId | None = None
    resume: bool = False
    resume_turn_id: str | None = Field(default=None, min_length=1, max_length=256)

    @model_validator(mode="after")
    def require_resume_id(self):
        """A reconnect can only attach to an identified request."""
        if self.agent_name == CHAT_AGENT_NAME and self.run_id is not None:
            raise ValueError("run_id is only valid for task questions")
        if self.resume_turn_id is not None and not (self.resume and self.run_id):
            raise ValueError("resume_turn_id requires a task run and resume")
        if self.resume and not self.request_id:
            raise ValueError("resume requires request_id")
        return self


class TaskDocumentRequest(BaseModel):
    """Read or save a task's original TASK.md without accepting arbitrary paths."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["read", "save"]
    agent_name: AgentName
    content: str | None = Field(default=None, min_length=1, max_length=100000)
    expected_mtime: str | None = Field(default=None, min_length=1, max_length=80)

    @model_validator(mode="after")
    def validate_action(self):
        """Require an editor revision for every write and reject irrelevant read inputs."""
        if self.action == "save":
            if self.content is None or not self.content.strip() or not self.expected_mtime:
                raise ValueError("save requires nonblank content and expected_mtime")
        elif self.model_fields_set & {"content", "expected_mtime"}:
            raise ValueError("read does not accept content or expected_mtime")
        return self


class ClientActivity(ClientModel):
    """For task activities, turn_id identifies a run and session_id may be empty during preparation."""

    session_id: str
    turn_id: str
    source: ActivitySource
    phase: ActivityPhase
    tool: str | None = None
    started_at: str | None = None


class AgentSessionView(ClientModel):
    """An authoritative Agent state and its ordered display messages."""

    agent: AgentView
    messages: list[AgentMessage] = Field(default_factory=list)
    activities: dict[str, ClientActivity] = Field(default_factory=dict)
    latest_task_run_id: str | None = None


class AgentSnapshot(AgentSessionView):
    """Replace state atomically on connection, session switch or history replacement."""

    type: Literal["snapshot"] = "snapshot"


class AgentUpdate(AgentSessionView):
    """Replace state and upsert complete messages without replaying token deltas."""

    type: Literal["update"] = "update"


class AgentHistoryUnavailable(ClientModel):
    """Retain the last displayable transcript while this session's rollout is unreadable."""

    type: Literal["history_unavailable"] = "history_unavailable"
    session_id: str


class AgentHeartbeat(ClientModel):
    """Transport liveness carries no application state."""

    type: Literal["heartbeat"] = "heartbeat"


class LocationCapability(ClientModel):
    """Location history wire revision understood by Studio."""

    version: Literal[1] = 1


class ClientInfo(ClientModel):
    """Client capabilities independent of component wiring and model credentials."""

    workspace_dir: str
    timezone: str | None
    resource_dir: str
    daily_dir: str
    digest_dir: str
    tag_key: str
    jobs: list[str]
    asr: bool
    tts: bool
    accept_resource_uploads: bool = False
    speech_revision: str
    location: LocationCapability | None = Field(default=None, exclude_if=lambda capability: capability is None)


class AgentPageRequest(AgentRequest):
    """Bound resource queries independently of the current conversation."""

    offset: int = Field(default=0, ge=0, strict=True)
    limit: int = Field(default=20, ge=1, le=100, strict=True)


class AgentInboxRequest(AgentPageRequest):
    """Observe inputs without claiming or acknowledging them."""

    state: Literal["all", "pending", "processing", "processed"] = "all"


class ListTaskRemindersRequest(AgentPageRequest):
    """Page reminders produced by one task Agent."""

    agent_name: AgentName
    state: Literal["all", "pending", "processed"] = "all"


class AgentReminderRequest(AgentRequest):
    """Read a reminder by record path, notification ID or Chat message ID."""

    message_id: str = Field(min_length=1)
