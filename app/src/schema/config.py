import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    field_validator,
    model_validator,
)

from ..utils.network import client_url

Language = Literal["en", "zh"]


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    def validate_jobs(self, jobs, path) -> None:
        """Check references to service Jobs when a component declares any."""


class MCPConfig(Settings):
    enabled: bool = True
    path: str = "/mcp"
    prefix: str = Field(default="", pattern=r"^[a-zA-Z0-9_.-]*$", max_length=127)

    def tool_name(self, job_name: str) -> str:
        name = self.prefix + job_name
        if len(name) > 128:
            raise ValueError(f"MCP tool name exceeds 128 characters for job {job_name}")
        return name

    @field_validator("path")
    @classmethod
    def canonical(cls, v):
        if not re.fullmatch(r"(/[a-zA-Z0-9_-]+)+", v) or v.split("/")[1] in {
            "api",
            "daemon",
            "jobs",
            "assets",
            "docs",
            "redoc",
            "openapi.json",
        }:
            raise ValueError("invalid MCP path")
        return v


class WebConfig(Settings):
    enabled: bool = False
    max_body_bytes: int = Field(default=1048576, ge=1)
    static_dir: str | None = None


class ServiceConfig(Settings):
    web: WebConfig = Field(default_factory=WebConfig)
    host: str = "127.0.0.1"
    port: int = Field(default=8080, ge=1, le=65535)
    mcp: MCPConfig = Field(default_factory=MCPConfig)
    token_env: str = Field(pattern=r"^[a-zA-Z_][a-zA-Z0-9_]*$")

    @property
    def client_url(self) -> str:
        return client_url(self.host, self.port)


def next_cron(expression: str, current: datetime) -> datetime | None:
    """Distinguish an exhausted calendar from one with no possible date."""
    from croniter import CroniterBadDateError, croniter

    try:
        return croniter(expression, current, max_years_between_matches=130).get_next(datetime).astimezone(UTC)
    except CroniterBadDateError:
        # Only a calendar with a previous occurrence can be complete.
        croniter(expression, current, max_years_between_matches=130).get_prev(datetime)
        return None


class Binding(Settings):
    backend: str = Field(min_length=1)
    settings: dict[str, Any] = Field(default_factory=dict)
    refs: dict[str, str | list[str]] = Field(default_factory=dict)


def step_bindings(steps, path="steps"):
    """Visit ordinary Steps with their exact configuration paths, including nested branches."""
    if not isinstance(steps, list):
        raise ValueError(f"{path}: expected a list of steps")
    for index, step in enumerate(steps):
        key = f"{path}[{index}]"
        if not isinstance(step, dict):
            raise ValueError(f"{key}: expected a step mapping")
        if "parallel" in step:
            yield from step_bindings(step["parallel"], key + ".parallel")
        elif "switch" in step:
            cases = step.get("cases")
            if not isinstance(cases, dict):
                raise ValueError(f"{key}: expected switch cases")
            for case, branch in cases.items():
                yield from step_bindings(branch, f"{key}.cases.{case}")
            yield from step_bindings(step.get("default", []), key + ".default")
        else:
            yield key, step


class JobConfig(Settings):
    enabled: bool = Field(default=True, strict=True)
    expose: bool = Field(default=True, strict=True)
    description: str = ""
    description_zh: str = ""
    defaults: dict[str, Any] = Field(default_factory=dict)
    steps: list[dict] = Field(min_length=1)
    lock_group: str | None = None
    cancel_on_disconnect: bool = True

    def bindings(self):
        return (step for _, step in step_bindings(self.steps))


class Schedule(Settings):
    job: str
    params: dict[str, JsonValue] = Field(default_factory=dict)
    cron: str | None = None
    interval_seconds: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    on_start: bool | str = False
    wake_on: str | None = Field(default=None, min_length=1)
    coalesce_seconds: float = Field(default=0, ge=0, allow_inf_nan=False)
    timezone: str = "UTC"
    enabled: bool = True

    @model_validator(mode="after")
    def timing(self):
        if self.cron is not None and self.interval_seconds is not None:
            raise ValueError("choose cron or interval_seconds")
        if self.cron is None and self.interval_seconds is None and not self.wake_on:
            raise ValueError("schedule requires cron, interval_seconds or wake_on")
        if self.on_start == "":
            raise ValueError("empty on_start job")
        try:
            zone = ZoneInfo(self.timezone)
            if self.cron is not None:
                next_cron(self.cron, datetime.now(zone))
        except (ZoneInfoNotFoundError, ValueError, KeyError, OverflowError) as exc:
            raise ValueError("invalid timezone, schedule or impossible date") from exc
        return self


class DaemonSettings(Settings):
    history_limit: int = Field(default=1000, ge=1)
    retention_days: int = Field(default=7, ge=1)
    failure_days: int = Field(default=30, ge=1)
    cleanup_interval: float = Field(default=21600, gt=0)
    drain_timeout: float = Field(default=15, gt=0)
    startup_timeout: float = Field(default=45, gt=0)


class LogSettings(Settings):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    max_file_mb: int = Field(default=50, ge=1)
    backup_count: int = Field(default=5, ge=1)
    total_limit_mb: int = Field(default=1024, ge=1)
    task_retention_days: int = Field(default=7, ge=1)


def valid_component_type(kind: str) -> bool:
    return kind not in {"step", "job", "task"} and bool(re.fullmatch(r"[\w-]+", kind))


class Workspace(Settings):
    root: str | None = None
    instance: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9_][a-zA-Z0-9_.-]*$", max_length=128)
    state_root: str | None = None
    resource_dir: str = "resource"

    @field_validator("root", "state_root")
    @classmethod
    def directory_root(cls, value):
        if value is not None and (not value.strip() or "\x00" in value):
            raise ValueError("expected a directory path or null")
        return value

    @field_validator("resource_dir")
    @classmethod
    def relative_resource_dir(cls, value):
        path = Path(value)
        if not value.strip() or not path.parts or path.anchor or ".." in path.parts or "\x00" in value:
            raise ValueError("resource_dir must be a relative directory inside the workspace")
        return path.as_posix()


class RuntimeConfig(Settings):
    """Shared deployment fields. A host may extend the workspace and add its own fields."""

    workspace: Workspace = Field(default_factory=Workspace)
    language: Language = "en"
    schedules: dict[str, Schedule] = Field(default_factory=dict)
    plugins: list[str] = Field(default_factory=list)
    job_history_limit: int = Field(default=100, ge=0)
    service: ServiceConfig
    daemon: DaemonSettings = Field(default_factory=DaemonSettings)
    logging: LogSettings = Field(default_factory=LogSettings)
    components: dict[str, dict[str, Binding]] = Field(default_factory=dict)
    jobs: dict[str, JobConfig] = Field(default_factory=dict)

    @classmethod
    def workspace_location(cls, data) -> dict:
        """Select only fields needed to find an existing daemon, before expanding variables."""
        if not isinstance(data, dict):
            raise ValueError("workspace must be a mapping")
        model = cls.model_fields["workspace"].annotation
        if not isinstance(model, type) or not issubclass(model, BaseModel):
            raise TypeError("workspace must be a Pydantic model")
        if unknown := data.keys() - model.model_fields.keys():
            raise ValueError(f"Unknown workspace field: {next(iter(unknown))}")
        return {key: data[key] for key in ("root", "instance", "state_root") if key in data}

    @model_validator(mode="after")
    def names(self):
        for name in (*self.jobs, *self.schedules):
            if not re.fullmatch(r"[\w-]+", name):
                raise ValueError(f"invalid name {name}")
        for key, names in self.components.items():
            if not valid_component_type(key) or not all(re.fullmatch(r"[\w-]+", x) for x in names):
                raise ValueError(f"invalid component: {key}")
        return self
