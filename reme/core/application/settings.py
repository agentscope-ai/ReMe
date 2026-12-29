"""ReMe application settings."""

import os
from zoneinfo import ZoneInfo

from pydantic import Field, field_validator

from reme_app.schema import RuntimeConfig

from ..schema import RemeUri
from ..workspace import WorkspaceDirectories


class ReMeConfig(RuntimeConfig):
    """ReMe-wide options. Individual backend settings and references stay on their bindings."""

    workspace: WorkspaceDirectories = Field(default_factory=WorkspaceDirectories)
    timezone: str | None = "Asia/Shanghai"
    allowed_paths: list[RemeUri] | None = None
    transfer_dirs: dict[str, str] = Field(default_factory=dict)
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
            from reme_app.utils import system_timezone

            system_timezone()
        return value
