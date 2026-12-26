"""Application configuration models."""

import os
from pathlib import Path
from typing import Annotated, Literal, Self
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..constants import (
    REME_DEFAULT_HOST,
    REME_DEFAULT_PORT,
    DEFAULT_MCP_PATH,
    FILE_TRANSFER_JOBS,
    INBOX_DIR,
    LOCATION_DIR,
    SKILLS_DIR,
    validate_service_address,
)
from ..enumeration import component_type_name
from .file_path import RemePath, portable_filename_key, workspace_relative
from .request import private_argument

_FILE_DIRS = ("project_dir", "resource_dir", "session_dir", "global_dir", "plugin_dir")


def _default_timezone() -> str:
    """Use the system's IANA timezone when it can be resolved."""
    from ..utils.timezone import default_timezone_name

    return default_timezone_name()


class ComponentConfig(BaseModel):
    """Base config for a component; extra fields allowed for backend-specific options."""

    model_config = ConfigDict(extra="allow", hide_input_in_errors=True)

    backend: str = Field(default="", description="Backend implementation class name")

    def constructor_options(self):
        return {"backend": self.backend, **self.model_extra}


class ServiceConfig(ComponentConfig):
    """Service settings shared by application startup and CLI discovery."""

    host: str = REME_DEFAULT_HOST
    port: int = Field(default=REME_DEFAULT_PORT, strict=True)
    mcp_path: str = DEFAULT_MCP_PATH
    jobs: list[str] | None = Field(default=None, description="Job allowlist. An empty list publishes nothing.")
    show_metadata: bool = False

    @field_validator("port", mode="before")
    @classmethod
    def parse_port(cls, value):
        """Allow numeric settings from the environment without coercing booleans or floats."""
        return int(value) if isinstance(value, str) and value.isdecimal() else value

    @model_validator(mode="after")
    def validate_listener_settings(self) -> Self:
        validate_service_address(self.host, self.port)
        if reserved := self.model_extra.keys() & {"api_token", "app_context"}:
            raise ValueError(f"Unsupported service settings: {sorted(reserved)}")
        return self

    @property
    def backend_options(self) -> dict:
        """Only pass listener settings to the selected service constructor."""
        return self.model_dump(exclude={"jobs", "show_metadata"})


_WORKER_OPTIONS = {"supervisor", "close_timeout"}
_JOB_OPTIONS = {
    "base": set(),
    "stream": {"stream_queue_size"},
    "background": _WORKER_OPTIONS,
    "cron": _WORKER_OPTIONS | {"cron", "wake_on", "coalesce_seconds"},
}


class JobConfig(ComponentConfig):
    """Config for a job — an ordered sequence of step components. Keyed by name in ApplicationConfig.jobs."""

    backend: str = "base"
    description: str = Field(
        default="", description="Default tool description. Add description_<language> for translations."
    )
    result_kind: Literal["auto", "image"] = Field(default="auto", description="Tool result representation")
    parameters: dict = Field(default_factory=dict, description="Job-level parameters")
    defaults: dict[str, object] = Field(default_factory=dict, description="Default arguments for each invocation")
    allowed_paths: list[Annotated[str, Field(strict=True, min_length=1)]] | None = Field(
        default=None, description="Additional workspace path limits applied to each invocation"
    )
    steps: list[ComponentConfig] = Field(default_factory=list, description="Ordered step configs")
    init_steps: list[ComponentConfig] = Field(
        default_factory=list,
        exclude_if=lambda value: not value,
        description="Cron Steps run once at startup before waiting for triggers.",
    )
    lock_group: str | None = Field(default=None, pattern=r"\S", description="Serialize runs in this application group")
    expose: bool = Field(
        default_factory=lambda data: data.get("backend") not in {"background", "cron"},
        strict=True,
        description="Allow external calls through supported interfaces. Cron and background Jobs default to false.",
    )
    enabled: bool = Field(
        default=True, strict=True, description="Whether to start, serve, and allow execution of this job"
    )
    track_execution: bool | None = Field(
        default=None,
        description="Record execution and step status in memory; defaults on for background/cron, off otherwise",
    )

    @model_validator(mode="after")
    def validate_job(self) -> Self:
        if reserved := sorted(filter(private_argument, self.defaults)):
            raise ValueError(f"Reserved Job defaults: {reserved}")
        properties = self.parameters.get("properties", {})
        if not isinstance(properties, dict):
            raise ValueError("Job parameter properties must be a mapping")
        for name, rule in properties.items():
            if isinstance(rule, dict) and "default" in rule:
                raise ValueError(f"Set the Job default for {name!r} in defaults")
        allowed = _JOB_OPTIONS.get(self.backend)
        for key, value in self.model_extra.items():
            if key.startswith("description_"):
                if not isinstance(value, str):
                    raise ValueError(f"{key} must be a string")
            elif allowed is not None and key not in allowed:
                raise ValueError(f"Unknown {self.backend} Job setting: {key}")
        if self.backend == "background" and self.expose:
            raise ValueError("Background Jobs require expose=false")
        if self.init_steps and self.backend != "cron":
            raise ValueError("Only cron Jobs support init_steps")
        return self

    def constructor_options(self):
        # Keep typed Step instances and custom Job arguments intact.
        options = dict(self)
        if self.backend != "cron":
            options.pop("init_steps")
        return options

    @property
    def all_steps(self) -> list[ComponentConfig]:
        return self.steps + self.init_steps


class WorkspaceDirectories(BaseModel):
    """Workspace-relative directories shared by applications and standalone components."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    resource_dir: str = Field(default="resource", description="Subdirectory for external assets")
    agent_dir: str = "reme_agents"
    storage_dir: str = "storage"
    index_dir: str = "indexes"
    project_dir: str = "project"
    session_dir: str = "session"
    plugin_dir: str = "plugin"
    global_dir: str = "global"

    @field_validator("agent_dir", *_FILE_DIRS, "storage_dir", "index_dir")
    @classmethod
    def validate_workspace_subdirectory(cls, value: str) -> str:
        """Require a normalized workspace-relative subdirectory."""
        return workspace_relative(value)

    @property
    def file_roots(self) -> tuple[RemePath, ...]:
        """Directories initialized by a writable workspace file system."""
        return tuple(map(self.workspace_path, _FILE_DIRS))

    def workspace_path(self, value):
        """Expand directory settings only in configured path lists. Explicit URIs stay literal."""
        if not isinstance(value, str) or value.startswith("remefs://"):
            return RemePath.parse(value)
        root, *parts = value.split("/")
        if root not in _FILE_DIRS:
            raise ValueError(f"Expected a workspace directory setting or remefs:// URI, got {value!r}")
        path = RemePath.from_relative(getattr(self, root))
        return path.join(parts) if parts else path


class ApplicationConfig(WorkspaceDirectories):
    """Root config for the ReMe application."""

    app_name: str = Field(default_factory=lambda: os.getenv("APP_NAME", "ReMe"), description="Application display name")
    environment: dict[str, str] = Field(
        default_factory=dict,
        description="Environment variables loaded once at startup and passed to agent subprocesses",
    )
    workspace_dir: str = Field(
        default=".reme",
        description="Workspace root directory for runtime files",
        validate_default=True,
    )
    enable_logo: bool = Field(default=True, description="Show ASCII logo on startup")
    timezone: str | None = Field(
        default_factory=_default_timezone,
        description="IANA timezone. Defaults to the system timezone, with Asia/Shanghai as a fallback. "
        "An explicit None uses process or host rules shared by dates and cron jobs.",
    )
    language: str = Field(default="", description="Default language for LLM interactions")
    log_to_console: bool = Field(default=True, description="Log to console")
    log_to_file: bool = Field(default=True, description="Log to file")
    plugins: list[str] = Field(default_factory=list, description="Installed plugins enabled for this app")
    service: ServiceConfig = Field(default_factory=ServiceConfig, description="Service endpoint config")
    jobs: dict[str, JobConfig] = Field(default_factory=dict, description="Job definitions keyed by job name")
    job_history_limit: int = Field(default=100, ge=0, description="Completed executions retained per job in memory")
    components: dict[str, dict[str, ComponentConfig]] = Field(
        default_factory=dict,
        description="Component registry keyed by type then name",
    )

    @field_validator("jobs")
    @classmethod
    def validate_job_names(cls, jobs):
        from ..core.job_scope import tool_name

        for name, job in jobs.items():
            tool_name(name)
            if name != "restart_service" and any(step.backend == "restart_service_step" for step in job.all_steps):
                raise ValueError("restart_service_step is reserved for the managed restart_service Job")
            if name in FILE_TRANSFER_JOBS and job.defaults:
                raise ValueError(f"Transfer arguments are set by the client. Job {name!r} cannot specify defaults")
        return jobs

    @model_validator(mode="after")
    def validate_directory_scopes(self) -> Self:
        """Keep ordinary note grants from exposing agent state, transcripts or read-only notes."""
        if not self.components.get("file_system"):
            return self
        reserved = (self.agent_dir, self.storage_dir, self.index_dir, INBOX_DIR, LOCATION_DIR)
        private = [RemePath.from_relative(portable_filename_key(path)) for path in reserved]
        if self.components.get("skill_catalog"):
            skills = RemePath((SKILLS_DIR,))
            if any(skills.is_within(p) or p.is_within(skills) for p in private):
                raise ValueError("Skill directory overlaps a private workspace directory")
            private.append(skills)
        for key in _FILE_DIRS:
            root = RemePath.from_relative(portable_filename_key(getattr(self, key)))
            for other in private:
                if root.is_within(other) or other.is_within(root):
                    raise ValueError(f"{key} overlaps a directory with different permissions: {other}")
            private.append(root)
        return self

    @field_validator("timezone")
    @classmethod
    def validate_local_timezone(cls, value: str | None) -> str | None:
        """Reject invalid IANA names before any agent, shell or cron job starts."""
        if value is not None:
            try:
                ZoneInfo(value)
            except (LookupError, ValueError) as error:
                raise ValueError(f"timezone must be an IANA timezone name: {value!r}") from error
        elif "TZ" in os.environ:
            from ..utils.timezone import system_timezone

            system_timezone()
        return value

    @field_validator("components", mode="before")
    @classmethod
    def normalize_component_types(cls, value):
        """Canonicalize built-in enums and allow plugin-defined component type names."""
        if value is None:
            return {}
        if not isinstance(value, dict):
            return value
        groups = {component_type_name(key): group for key, group in value.items()}
        if invalid := groups.keys() & {"service", "job", "step"}:
            raise ValueError(f"Invalid types under components: {', '.join(sorted(invalid))}")
        return groups

    @field_validator("workspace_dir", mode="before")
    @classmethod
    def normalize_workspace_dir(cls, value) -> str:
        """Expand home-relative paths once so every component sees the same absolute workspace."""
        return str(Path(value).expanduser().resolve(strict=False))
