"""Generic durable inbox items and execution receipts."""

from hashlib import sha256

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, JsonValue, field_validator, model_validator

from .event import Event
from .proactive_runtime import AgentName, InboxPriority
from .proactive_trace import InputTrace


class InboxItem(BaseModel):
    """A stable identity with JSON content owned by the input producer."""

    model_config = ConfigDict(extra="allow", frozen=True, allow_inf_nan=False, revalidate_instances="always")

    __pydantic_extra__: dict[str, JsonValue] = Field(init=False)
    id: str = Field(min_length=1, max_length=128)


class InboxReceipt(BaseModel):
    """The durable commit point for one processed input batch."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    item_ids: list[str] = Field(min_length=1)
    consume_ts: AwareDatetime
    metadata: dict[str, JsonValue] = Field(default_factory=dict)


class NotificationRef(BaseModel):
    """A durable reminder, either inline or referencing a user-owned daily record."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: int = Field(default=1, ge=1, le=1)
    id: str = Field(min_length=1, max_length=128)
    source_agent: AgentName
    record_path: str | None = None
    paths: list[str] = Field(default_factory=list)
    message: str | None = Field(default=None, min_length=1, max_length=100000)
    priority: InboxPriority | None = None
    created_at: AwareDatetime
    trace: InputTrace | None = None
    required: bool = Field(default=False, exclude_if=lambda value: not value)

    _valid_paths = field_validator("paths")(Event.validate_paths.__func__)

    @staticmethod
    def identity(path: str) -> str:
        """Keep long workspace paths out of queue identifiers."""
        Event.validate_paths([path])
        return "notification-" + sha256(path.encode()).hexdigest()

    @model_validator(mode="after")
    def validate_identity(self):
        """Keep record and inline identities stable across delivery retries."""
        if self.record_path is None:
            if self.trace is None or self.priority is None or self.message is None or not self.message.strip():
                raise ValueError("Inline reminders require a message, priority and input trace")
            expected = self.message_identity(self.source_agent, self.trace.run_id)
        else:
            if self.message is not None or self.priority is not None:
                raise ValueError("Record reminders read their message and priority from the record")
            expected = self.identity(self.record_path)
        if self.id != expected:
            raise ValueError("Notification id must identify its source record or task round")
        return self

    @staticmethod
    def message_identity(source_agent, run_id):
        """One inline reminder per task round; repeated calls reuse its identity."""
        return "notification-" + sha256(f"{source_agent}\0{run_id}".encode()).hexdigest()

    @property
    def version_key(self):
        """Record paths remain editable; inline content is identified by its queue id."""
        return self.record_path or self.id

    @classmethod
    def from_record(cls, source_agent, record_path, created_at, *, trace=None, required=False):
        """Freeze the reference once the source input batch is committed."""
        return cls(
            id=cls.identity(record_path),
            source_agent=source_agent,
            record_path=record_path,
            created_at=created_at,
            trace=trace,
            required=required,
        )
