"""Application configuration models."""

import os
import re
from pathlib import Path
from typing import Literal, Self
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
)
from ..enumeration import component_type_name
from .file_path import RemePath, workspace_relative

_FILE_DIRS = ("project_dir", "resource_dir", "session_dir", "global_dir", "plugin_dir")


def _default_timezone() -> str:
    """Use the system's IANA timezone when it can be resolved."""
    from ..utils.timezone import default_timezone_name

    return default_timezone_name()


class ComponentConfig(BaseModel):
    """Base config for a component; extra fields allowed for backend-specific options."""

    model_config = ConfigDict(extra="allow")

    backend: str = Field(default="", description="Backend implementation class name")

    def constructor_options(self):
        return {"backend": self.backend, **self.model_extra}


class ServiceConfig(ComponentConfig):
    """Service settings shared by application startup and CLI discovery."""

    host: str = REME_DEFAULT_HOST
    port: int = REME_DEFAULT_PORT
    mcp_path: str = DEFAULT_MCP_PATH
    jobs: list[str] | None = Field(default=None, description="Job allowlist. An empty list publishes nothing.")
    show_metadata: bool = False
    cli_aliases: dict[str, str] = Field(default_factory=dict, description="CLI action names mapped to Job names")

    @property
    def backend_options(self) -> dict:
        """Only pass listener settings to the selected service constructor."""
        return self.model_dump(exclude={"jobs", "cli_aliases", "show_metadata", "api_token", "app_context"})

    @model_validator(mode="after")
    def validate_endpoint(self) -> Self:
        if self.backend == "cli" or {"job", "job_args"}.intersection(self.model_extra or {}):
            raise ValueError("Use 'reme start job=<name>' for local execution")
        return self

    @field_validator("cli_aliases")
    @classmethod
    def validate_cli_aliases(cls, aliases: dict[str, str]) -> dict[str, str]:
        """Each shortcut must resolve directly to a Job callable with ordinary arguments."""
        reserved = {"start", "plugins", "find_reme", "list", "mcp"} | FILE_TRANSFER_JOBS
        for alias, job in aliases.items():
            for name in (alias, job):
                if not re.fullmatch(r"\w[\w.-]*", name) or name in reserved:
                    raise ValueError(f"Invalid or reserved CLI name: {name!r}")
            if job in aliases:
                raise ValueError(f"CLI alias {alias!r} targets another alias: {job!r}")
        return aliases


class JobConfig(ComponentConfig):
    """Config for a job — an ordered sequence of step components. Keyed by name in ApplicationConfig.jobs."""

    backend: str = "base"
    description: str = Field(
        default="", description="Default tool description. Add description_<language> for translations."
    )
    result_kind: Literal["auto", "image"] = Field(default="auto", description="Tool result representation")
    parameters: dict = Field(default_factory=dict, description="Job-level parameters")
    steps: list[ComponentConfig] = Field(default_factory=list, description="Ordered step configs")
    init_steps: list[ComponentConfig] = Field(
        default_factory=list,
        exclude_if=lambda value: not value,
        description="Cron Steps run once at startup before waiting for triggers.",
    )
    lock_group: str | None = Field(default=None, pattern=r"\S", description="Serialize runs in this application group")
    exposure: Literal["internal", "http", "tool"] = Field(
        default_factory=lambda data: {"background": "internal", "cron": "internal", "stream": "http"}.get(
            data.get("backend"), "tool"
        )
    )
    enabled: bool = Field(default=True, description="Whether to start, serve, and allow execution of this job")
    track_execution: bool | None = Field(
        default=None,
        description="Record execution and step status in memory; defaults on for background/cron, off otherwise",
    )

    @model_validator(mode="after")
    def validate_job(self) -> Self:
        for key, value in self.model_extra.items():
            if key.startswith("description_") and not isinstance(value, str):
                raise ValueError(f"{key} must be a string")
        if {"enable_serve", "enable_tool"}.intersection(self.model_extra):
            raise ValueError("Set Job visibility with exposure")
        if self.backend == "background" and self.exposure != "internal":
            raise ValueError("Background Jobs require internal exposure")
        if self.backend == "stream" and self.exposure == "tool":
            raise ValueError("Stream Jobs cannot have tool exposure")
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


class ApplicationConfig(BaseModel):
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
    resource_dir: str = Field(default="resource", description="Subdirectory for external assets")
    agent_dir: str = "reme_agents"
    storage_dir: str = "storage"
    index_dir: str = "indexes"
    project_dir: str = "project"
    session_dir: str = "session"
    plugin_dir: str = "plugin"
    global_dir: str = "global"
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

    @model_validator(mode="before")
    @classmethod
    def validate_directory_names(cls, values):
        """Reject unknown directory settings instead of silently using default roots."""
        if isinstance(values, dict):
            for name in values:
                if isinstance(name, str) and name.endswith("_dir") and name not in cls.model_fields:
                    raise ValueError(f"Unknown workspace directory setting: {name}")
        return values

    @model_validator(mode="after")
    def validate_public_names(self) -> Self:
        """Only the assembled application knows the complete set of configured Jobs."""
        from ..core.job_scope import public_jobs, tool_name

        conflicts = self.service.cli_aliases.keys() & self.jobs.keys()
        if conflicts:
            raise ValueError(f"CLI aliases shadow configured Jobs: {', '.join(sorted(conflicts))}")
        published = {}
        for name, job in public_jobs(self.jobs, self.service.jobs, tools_only=True):
            tool = tool_name(name)
            if tool in published:
                raise ValueError(f"Conflicting tool name {tool!r} for Jobs {published[tool]!r} and {name!r}")
            published[tool] = name
        return self

    def workspace_path(self, value):
        """Expand directory settings only in configured path lists. Explicit URIs stay literal."""
        if not isinstance(value, str) or value.startswith("remefs://"):
            return RemePath.parse(value)
        root, *parts = value.split("/")
        if root not in _FILE_DIRS:
            raise ValueError(f"Expected a workspace directory setting or remefs:// URI, got {value!r}")
        path = RemePath.from_relative(getattr(self, root))
        return path.join(parts) if parts else path

    @model_validator(mode="after")
    def validate_directory_scopes(self) -> Self:
        """Keep ordinary note grants from exposing agent state, transcripts or read-only notes."""
        if not self.components.get("file_system"):
            return self
        reserved = (self.agent_dir, self.storage_dir, self.index_dir, INBOX_DIR, LOCATION_DIR)
        private = [RemePath.from_relative(path.casefold()) for path in reserved]
        if self.components.get("skill_catalog"):
            skills = RemePath((SKILLS_DIR,))
            if any(skills.is_within(p) or p.is_within(skills) for p in private):
                raise ValueError("Skill directory overlaps a private workspace directory")
            private.append(skills)
        for key in _FILE_DIRS:
            root = RemePath.from_relative(getattr(self, key).casefold())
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

    @field_validator(
        "agent_dir",
        *_FILE_DIRS,
        "storage_dir",
        "index_dir",
    )
    @classmethod
    def validate_workspace_subdirectory(cls, value: str) -> str:
        """Require a normalized workspace-relative subdirectory."""
        if value == ".":
            raise ValueError("a workspace subdirectory must be below the workspace root")
        return workspace_relative(value)
