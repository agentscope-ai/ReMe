"""Proactive task definitions and structured model results."""

from datetime import datetime
from typing import Annotated, Literal

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    ValidationInfo,
    field_validator,
    model_validator,
)

from ..constants import CHAT_AGENT_NAME
from .agent_message import ClientModel
from .agent_skill import SkillName
from .auto_project import MemoryScope, validate_projects
from .proactive_runtime import (
    AgentName,
    AgentReminder,
    AgentRuntimeBinding,
    InboxPriority,
    RequestId,
    validate_agent_name,
    validate_binding_names,
)

TIME_EVENT_SOURCE = "time"
MARKDOWN_CHECK_TOOL = "check_markdown"
INTERVAL_CONTROL_TOOL = "control_proactive_runtime"
INTERVAL_CONTROL_SKILL = "plan-next-wakeup"
BackgroundAgentType = Literal["event", "time", "interval"]
DelayMinutes = Annotated[int, Field(strict=True, ge=0, le=2_147_483_647)]
IntervalMinutes = Annotated[int, Field(strict=True, gt=0, le=2_147_483_647)]


def validate_runtime_names(names, *, allow_empty=False):
    """Validate recipient identities and preserve their configured order."""
    if not isinstance(names, list) or not names and not allow_empty:
        raise ValueError("runtime_names must be a list" if allow_empty else "runtime_names must be a nonempty list")
    targets = [validate_agent_name(name) for name in names]
    if len({name.casefold() for name in targets}) != len(targets):
        raise ValueError("runtime_names must be unique")
    return targets


class NotificationWindow(BaseModel):
    """An application-local notification window; equal endpoints mean all day."""

    model_config = ConfigDict(extra="forbid")

    start: str = Field(pattern=r"^(?:[01][0-9]|2[0-3]):[0-5][0-9]$")
    end: str = Field(pattern=r"^(?:[01][0-9]|2[0-3]):[0-5][0-9]$")

    def allows(self, now: datetime) -> bool:
        """Include the opening minute and exclude the closing minute."""
        current = now.strftime("%H:%M")
        if self.start == self.end:
            return True
        if self.start < self.end:
            return self.start <= current < self.end
        return current >= self.start or current < self.end


def default_notification_windows() -> list[NotificationWindow]:
    """Give each task its own morning and afternoon reminder periods."""
    return [NotificationWindow(start="09:00", end="12:00"), NotificationWindow(start="14:00", end="23:00")]


class EventTrigger(ClientModel):
    """Run a nonempty event inbox after enough QA turns or a maximum interval."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    pending_turns_threshold: int = Field(default=20, ge=0, strict=True)
    max_interval_hours: float = Field(default=6, gt=0, strict=True)


class ProactiveRuntimeSettings(ClientModel):
    """One set of editable settings shared by task definitions and client views."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    enabled: StrictBool = True
    schedule: str | None = None
    interval_minutes: IntervalMinutes | None = None
    min_trigger_interval_seconds: float = Field(default=0, ge=0)
    event_trigger: EventTrigger | None = None
    notify_windows: list[NotificationWindow] = Field(default_factory=default_notification_windows)
    projects: dict[str, list[str]] = Field(default_factory=dict)

    _projects = field_validator("projects", mode="before")(validate_projects)

    def allows_notifications(self, now: datetime) -> bool:
        """An empty list is unrestricted; otherwise any matching period permits delivery."""
        return not self.notify_windows or any(window.allows(now) for window in self.notify_windows)

    @field_validator("min_trigger_interval_seconds", mode="before")
    @classmethod
    def numeric_interval(cls, value):
        """Do not interpret booleans or numeric strings as delays."""
        if type(value) not in (int, float):
            raise ValueError("min_trigger_interval_seconds must be a number")
        return value

    @field_validator("schedule")
    @classmethod
    def validate_schedule(cls, expression):
        """Validate the optional schedule independently of observation processing."""
        if expression is not None:
            from croniter import croniter

            if not expression or not croniter.is_valid(expression):
                raise ValueError("schedule must be a valid expression")
        return expression


class ProactiveRuntimeDefaults(AgentRuntimeBinding):
    """Defaults shared by preset and dynamically created background Runtimes."""

    skills: list[SkillName] = Field(default_factory=lambda: ["proactive-record"])
    max_batch_events: int = Field(default=20, ge=1, strict=True)
    max_local_search_calls: int = Field(default=10, ge=1, strict=True)
    recent_history_hours: int = Field(default=24, ge=1, strict=True)

    @model_validator(mode="after")
    def bind_markdown_check(self):
        """Record and memory skills share the same mandatory validation capability."""
        if {"proactive-record", "memory-dream"}.intersection(self.skills):
            self.job_tools = list(dict.fromkeys([*self.job_tools, MARKDOWN_CHECK_TOOL]))
        return self


class EventBatch(BaseModel):
    """A durable input selection with project assignments frozen until consumption."""

    model_config = ConfigDict(extra="forbid")

    event_ids: list[Annotated[str, Field(min_length=1, max_length=128)]]
    project_names: dict[str, str | None] = Field(default_factory=dict)

    @field_validator("event_ids")
    @classmethod
    def distinct_events(cls, values):
        """Reject ambiguous persisted selections instead of expanding their scope."""
        if len(values) != len(set(values)):
            raise ValueError("event batch identities must be distinct")
        return values

    @model_validator(mode="after")
    def complete_routing(self):
        """A frozen project selection accounts for every selected input exactly once."""
        from .auto_project import validate_project_name

        if self.project_names and set(self.project_names) != set(self.event_ids):
            raise ValueError("Project batch routing must cover every selected event")
        for name in self.project_names.values():
            if name is not None and validate_project_name(name) != name:
                raise ValueError("Invalid frozen project name")
        return self


class ProactiveRuntimeConfig(ProactiveRuntimeDefaults, ProactiveRuntimeSettings):
    """A named task with internal batching limits; requirements live in TASK.md."""

    agent_name: AgentName
    agent_type: BackgroundAgentType
    first_delay_minutes: DelayMinutes = 0
    memory_scope: MemoryScope | None = None

    def wiring(self):
        """Separate immutable identity and session bindings from editable settings."""
        return self.model_dump(
            include=ProactiveRuntimeConfig.model_fields.keys() - ProactiveRuntimeSettings.model_fields.keys(),
        )

    @field_validator("agent_name")
    @classmethod
    def safe_name(cls, value: str) -> str:
        """Task names identify workspace files; Remy owns the main conversation."""
        if value.casefold() == CHAT_AGENT_NAME.casefold():
            raise ValueError(f"{CHAT_AGENT_NAME} is a reserved agent name")
        return value

    @model_validator(mode="after")
    def validate_trigger(self):
        """The explicit type owns scheduling and event admission policy."""
        if self.projects and self.memory_scope != "project":
            raise ValueError("projects requires memory_scope=project")
        if self.memory_scope is not None:
            if "memory-dream" not in self.skills or "proactive-record" in self.skills:
                raise ValueError("Memory scopes require memory-dream without proactive-record")
            if self.memory_scope == "project" and self.agent_type != "event":
                raise ValueError("Project memory requires an event Runtime")
        elif "memory-dream" in self.skills:
            raise ValueError("memory-dream requires an explicit memory_scope")
        if self.agent_type == "time" and self.schedule is None:
            raise ValueError("Time-triggered tasks require a schedule")
        if self.agent_type != "time" and self.schedule is not None:
            raise ValueError("Only Cron tasks can have a schedule")
        if self.event_trigger is not None and (self.agent_type != "event" or self.min_trigger_interval_seconds):
            raise ValueError("Event batching requires an event task without a separate cooldown")
        if self.agent_type == "interval":
            if "proactive-record" not in self.skills or self.min_trigger_interval_seconds:
                raise ValueError("Interval tasks require proactive-record and cannot use event cooldown")
        elif self.first_delay_minutes or self.interval_minutes is not None:
            raise ValueError("Only interval tasks accept interval settings")
        if INTERVAL_CONTROL_TOOL in self.job_tools:
            raise ValueError("Interval control is bound by the runtime")
        if INTERVAL_CONTROL_SKILL in self.skills:
            raise ValueError("plan-next-wakeup is bound by the runtime")
        return self


class CreateProactiveRuntimeConfig(ProactiveRuntimeConfig):
    """Accept initial task text only when creating an Agent."""

    task_description: str | None = Field(default=None, min_length=1, max_length=100000)

    @field_validator("task_description")
    @classmethod
    def nonblank_task_description(cls, value: str) -> str:
        """Reject blank task descriptions and preserve the original Markdown."""
        if value is not None and not value.strip():
            raise ValueError("task_description must not be blank")
        return value


class IntervalOverride(BaseModel):
    """One user-selected occurrence, tied to the preceding successful run."""

    model_config = ConfigDict(extra="forbid")

    trigger_at: AwareDatetime
    after_run_id: RequestId | None


class ProactiveRuntimeDefinition(ProactiveRuntimeConfig):
    """The creation name is the immutable application identity, including after restoration."""

    model_config = ConfigDict(extra="forbid")

    created_at: AwareDatetime
    deleted_at: AwareDatetime | None = None
    interval_override: IntervalOverride | None = None


class ControlProactiveRuntimeRequest(BaseModel):
    """Propose a schedule change for the calling automatic round."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["reschedule", "finish"]
    delay_minutes: IntervalMinutes | None = None

    @model_validator(mode="after")
    def validate_delay(self):
        """Require a positive delay only for the reschedule action."""
        if (self.action == "reschedule" and self.delay_minutes is None) or (
            self.action == "finish" and "delay_minutes" in self.model_fields_set
        ):
            raise ValueError("Only reschedule requires delay_minutes")
        return self


class ProactiveRecordDecision(BaseModel):
    """The inbox delivery decision in a daily record's frontmatter."""

    model_config = ConfigDict(extra="forbid")

    reminder_priority: Literal[InboxPriority, "skip"]
    reminder_message: str = Field(max_length=100000)

    @classmethod
    def parse(cls, value):
        """Read only the fields used by the round, including after structured generation."""
        return cls.model_validate(value, extra="ignore")

    @field_validator("reminder_message", mode="before")
    @classmethod
    def validate_reminder_text(cls, value, info: ValidationInfo):
        """Accept an empty YAML value for a skipped reminder."""
        if info.data.get("reminder_priority") == "skip":
            return "" if value is None else value
        if isinstance(value, str) and not value.strip():
            raise ValueError("reminder_message must not be blank")
        return value

    def reminder(self, path: str) -> AgentReminder | None:
        """Build the reminder identified by its source daily record."""
        if self.reminder_priority == "skip":
            return None
        return AgentReminder(priority=self.reminder_priority, message=self.reminder_message, id=path)


class ManageProactiveRuntimeRequest(ProactiveRuntimeSettings):
    """Named task operations expose only the fields relevant to each action."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["list", "create", "status", "update", "delete", "query"]
    agent_name: AgentName | None = None
    agent_type: BackgroundAgentType | None = None
    memory_scope: MemoryScope | None = None
    first_delay_minutes: DelayMinutes | None = None
    next_delay_minutes: DelayMinutes | None = None
    skills: list[SkillName] | None = None
    job_tools: list[str] | None = None
    task_description: str | None = Field(default=None, min_length=1, max_length=100000)
    question: str | None = Field(default=None, min_length=1, max_length=100000)
    run_id: RequestId | None = None

    _valid_names = field_validator("skills", "job_tools", mode="before")(validate_binding_names)

    @field_validator("task_description", "question")
    @classmethod
    def nonblank_text(cls, value):
        """Keep task text verbatim while rejecting whitespace-only requests."""
        if value is not None and not value.strip():
            raise ValueError("must not be blank")
        return value

    @model_validator(mode="after")
    def action_arguments(self):
        """Reject unused fields instead of silently ignoring misspecified calls."""
        settings = ProactiveRuntimeSettings.model_fields.keys()
        required, allowed = {
            "list": (set(), set()),
            "create": (
                {"agent_name", "agent_type"},
                settings
                | {
                    "agent_name",
                    "agent_type",
                    "task_description",
                    "skills",
                    "job_tools",
                    "first_delay_minutes",
                    "memory_scope",
                },
            ),
            "status": ({"agent_name"}, {"agent_name"}),
            "update": ({"agent_name"}, settings | {"agent_name", "next_delay_minutes"}),
            "delete": ({"agent_name"}, {"agent_name"}),
            "query": ({"agent_name", "question"}, {"agent_name", "question", "run_id"}),
        }[self.action]
        supplied = self.model_fields_set - {"action"}
        if supplied - allowed:
            raise ValueError(f"{self.action} does not accept: {', '.join(sorted(supplied - allowed))}")
        missing = {key for key in required if getattr(self, key) is None}
        if missing:
            raise ValueError(f"{self.action} requires: {', '.join(sorted(missing))}")
        if any(key in supplied and getattr(self, key) is None for key in ("first_delay_minutes", "next_delay_minutes")):
            raise ValueError("Delay minutes cannot be null")
        if (
            self.action == "create"
            and self.agent_type != "interval"
            and supplied
            & {
                "first_delay_minutes",
                "interval_minutes",
            }
        ):
            raise ValueError("Only interval tasks accept interval settings")
        if self.action == "update" and not supplied & (settings | {"next_delay_minutes"}):
            raise ValueError("update requires at least one setting")
        return self
