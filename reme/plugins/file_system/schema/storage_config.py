"""Storage backend configuration."""

from pydantic import Field, field_validator

from reme.app import Settings
from reme.core.schema.file_path import directory_parts, workspace_relative
from reme.core.schema.validation import PositiveInt


class StorageConfig(Settings, strict=True):
    max_concurrent_operations: PositiveInt = 16


class LocalStorageConfig(StorageConfig):
    path: str = "."

    @field_validator("path")
    @classmethod
    def relative_path(cls, value):
        return workspace_relative(value, allow_root=True)


class SSHStorageConfig(StorageConfig):
    host: str = Field(pattern=r"^[a-zA-Z0-9_][a-zA-Z0-9_.-]*(?:@[a-zA-Z0-9_][a-zA-Z0-9_.-]*)?$")
    path: str
    port: int | None = Field(default=None, ge=1, le=65535)
    identity_file: str | None = Field(default=None, min_length=1)
    known_hosts: str | None = Field(default=None, min_length=1)
    timeout_seconds: PositiveInt = 30

    @field_validator("path")
    @classmethod
    def remote_directory(cls, value):
        if not value.startswith("/") or value == "/":
            raise ValueError("SSH storage requires an absolute directory below /")
        directory_parts(value[1:])
        return value
