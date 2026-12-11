"""Application configuration models."""

import os
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..enumeration import component_type_name
from .event import Event


def _default_timezone() -> str:
    """Use the system's IANA timezone when it can be resolved."""
    from ..utils.timezone_utils import default_timezone_name

    return default_timezone_name()


class ComponentConfig(BaseModel):
    """Base config for a component; extra fields allowed for backend-specific options."""

    model_config = ConfigDict(extra="allow")

    backend: str = Field(default="", description="Backend implementation class name")


class JobConfig(ComponentConfig):
    """Config for a job — an ordered sequence of step components. Keyed by name in ApplicationConfig.jobs."""

    description: str = Field(default="", description="Human-readable description")
    result_kind: Literal["auto", "image"] = Field(default="auto", description="Tool result representation")
    parameters: dict = Field(default_factory=dict, description="Job-level parameters")
    steps: list[ComponentConfig] = Field(default_factory=list, description="Ordered step configs")
    init_steps: list[ComponentConfig] = Field(
        default_factory=list,
        description="Cron-only steps run before entering the schedule; must be idempotent for supervisor retries",
    )
    enable_serve: bool = Field(default=True, description="Whether to expose this job through the service layer")
    enabled: bool = Field(default=True, description="Whether to start, serve, and allow execution of this job")
    track_execution: bool | None = Field(
        default=None,
        description="Record execution and step status in memory; defaults on for background/cron, off otherwise",
    )


class ApplicationConfig(BaseModel):
    """Root config for the ReMe application."""

    app_name: str = Field(default=os.getenv("APP_NAME", "ReMe"), description="Application display name")
    environment: dict[str, str] = Field(
        default_factory=dict,
        description="Environment variables loaded once at startup and passed to agent subprocesses",
    )
    workspace_dir: str = Field(
        default=".reme",
        description="Workspace root directory for runtime files",
        validate_default=True,
    )
    metadata_dir: str = Field(default="metadata", description="Subdirectory for ReMe persistent state")
    session_dir: str = Field(default="session", description="Subdirectory for persisted agent sessions")
    # dialog_dir was removed; standard transcripts are always derived as ``{session_dir}/dialog``.
    mem_session_dir: str = Field(default="mem_session", description="Subdirectory for persisted agent sessions")
    resource_dir: str = Field(default="resource", description="Subdirectory for external assets")
    reme_agent_dir: str = Field(default="reme_agents", description="Subdirectory for application-owned agents")
    daily_dir: str = Field(default="daily", description="Subdirectory for daily memory")
    digest_dir: str = Field(default="digest", description="Subdirectory for digest memory")
    project_dir: str = Field(default="project", description="Workspace-relative root for project Todo and Idea files")
    enable_logo: bool = Field(default=True, description="Show ASCII logo on startup")
    timezone: str | None = Field(
        default_factory=_default_timezone,
        description="IANA timezone. Defaults to the system timezone, with Asia/Shanghai as a fallback. "
        "An explicit None uses process or host rules shared by dates and cron jobs.",
    )
    language: str = Field(default="", description="Default language for LLM interactions")
    log_to_console: bool = Field(default=True, description="Log to console")
    log_to_file: bool = Field(default=True, description="Log to file")
    mcp_servers: dict[str, dict] = Field(default_factory=dict, description="MCP server configs by name")
    plugins: list[str] = Field(default_factory=list, description="Installed plugins enabled for this app")
    service: ComponentConfig = Field(default_factory=ComponentConfig, description="Service endpoint config")
    jobs: dict[str, JobConfig] = Field(default_factory=dict, description="Job definitions keyed by job name")
    thread_pool_max_workers: int = Field(default=0, description="Max worker threads; 0 to disable")
    job_history_limit: int = Field(default=100, ge=0, description="Completed executions retained per job in memory")
    components: dict[str, dict[str, ComponentConfig]] = Field(
        default_factory=dict,
        description="Component registry keyed by type then name",
    )

    @property
    def workspace_directories(self) -> tuple[Path, ...]:
        """Directories materialized when this application starts."""
        root = Path(self.workspace_dir)
        subdirs = (
            self.metadata_dir,
            self.session_dir,
            self.mem_session_dir,
            self.resource_dir,
            self.daily_dir,
            self.digest_dir,
            self.project_dir,
        )
        return (root, *(root / name for name in subdirs if name))

    @field_validator("timezone")
    @classmethod
    def validate_local_timezone(cls, value: str | None) -> str | None:
        """Validate an explicit process timezone before local-time jobs start."""
        if value is None and "TZ" in os.environ:
            from ..utils.timezone_utils import system_timezone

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
        return {component_type_name(component_type): group for component_type, group in value.items()}

    @field_validator("workspace_dir", mode="before")
    @classmethod
    def normalize_workspace_dir(cls, value) -> str:
        """Expand home-relative paths once so every component sees the same absolute workspace."""
        return str(Path(value).expanduser().resolve(strict=False))

    @field_validator("session_dir")
    @classmethod
    def validate_session_dir(cls, value: str) -> str:
        """Keep standard session storage inside the configured workspace."""
        path = value.strip()
        if PurePosixPath(path.replace("\\", "/")).is_absolute() or PureWindowsPath(path).anchor:
            raise ValueError("session_dir must be a workspace-relative path")
        return value

    @field_validator("reme_agent_dir", "project_dir")
    @classmethod
    def validate_workspace_subdirectory(cls, value: str) -> str:
        """Require a normalized workspace-relative subdirectory."""
        return Event.validate_paths([value])[0]
