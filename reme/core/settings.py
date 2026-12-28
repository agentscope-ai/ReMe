"""Directory layout and trusted workspace settings for ReMe."""

import os
from zoneinfo import ZoneInfo

from pydantic import Field, field_validator, model_validator

from ..app.schema.config import RuntimeConfig, Workspace
from .constants import INBOX_DIR, LOCATION_DIR, SKILLS_DIR
from .schema.file_path import RemePath, RemeUri, portable_filename_key, workspace_relative

_FILE_DIRS = ("project_dir", "resource_dir", "session_dir", "global_dir", "plugin_dir")


class WorkspaceDirectories(Workspace):
    """Workspace-relative directories shared by applications and standalone components."""

    agent_dir: str = "reme_agents"
    storage_dir: str = "storage"
    index_dir: str = "indexes"
    project_dir: str = "project"
    session_dir: str = "session"
    plugin_dir: str = "plugin"
    global_dir: str = "global"

    @field_validator("agent_dir", *_FILE_DIRS, "storage_dir", "index_dir", mode="before")
    @classmethod
    def validate_workspace_subdirectory(cls, value: str) -> str:
        """Require a normalized workspace-relative subdirectory."""
        return workspace_relative(value) if isinstance(value, str) else value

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

    @model_validator(mode="after")
    def validate_directory_scopes(self):
        """Keep note grants from exposing agent state or crossing other directory grants."""
        self.check_directories((INBOX_DIR, LOCATION_DIR, SKILLS_DIR))
        return self

    def check_directories(self, reserved):
        """Keep notes, indexes, stores and agent state in separate directory trees."""
        private = [RemePath.from_relative(portable_filename_key(path)) for path in reserved]
        for key in ("agent_dir", "storage_dir", "index_dir", *_FILE_DIRS):
            root = RemePath.from_relative(portable_filename_key(getattr(self, key)))
            for other in private:
                if root.is_within(other) or other.is_within(root):
                    raise ValueError(f"{key} overlaps a directory with different permissions: {other}")
            private.append(root)


class ReMeConfig(RuntimeConfig):
    """ReMe-wide options. Individual backend settings and references stay on their bindings."""

    workspace: WorkspaceDirectories = Field(default_factory=WorkspaceDirectories)
    timezone: str | None = "Asia/Shanghai"
    allowed_paths: list[RemeUri] | None = None
    allow_host_python: bool = Field(default=False, strict=True)
    environment: dict[str, str] = Field(default_factory=dict)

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
            from .timezone import system_timezone

            system_timezone()
        return value
