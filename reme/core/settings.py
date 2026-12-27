"""Directory layout and trusted workspace settings for ReMe."""

import os
from zoneinfo import ZoneInfo

from pydantic import ConfigDict, Field, field_validator, model_validator

from ..app import Settings
from ..schema.file_path import RemePath, portable_filename_key, workspace_relative
from .constants import INBOX_DIR, LOCATION_DIR, SKILLS_DIR

_FILE_DIRS = ("project_dir", "resource_dir", "session_dir", "global_dir", "plugin_dir")


class WorkspaceDirectories(Settings):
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

    timezone: str | None = "Asia/Shanghai"

    @model_validator(mode="after")
    def validate_directory_scopes(self):
        """Keep note grants from exposing agent state or crossing other directory grants."""
        reserved = (self.agent_dir, self.storage_dir, self.index_dir, INBOX_DIR, LOCATION_DIR, SKILLS_DIR)
        private = [RemePath.from_relative(portable_filename_key(path)) for path in reserved]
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
            from .timezone import system_timezone

            system_timezone()
        return value
