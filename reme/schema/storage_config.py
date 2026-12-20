"""Storage backend configuration."""

from pydantic import Field, field_validator
from .file_path import BackendPath, workspace_relative
from .common import StrictModel, PositiveInt


class StorageConfig(StrictModel):
    max_concurrent_operations: PositiveInt = 16


class LocalStorageConfig(StorageConfig):
    path: str = "."

    @field_validator("path")
    @classmethod
    def relative_path(cls, value):
        path = workspace_relative(value, allow_root=True)
        if path != ".":
            BackendPath(tuple(path.split("/")))
        return path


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
        if not value.startswith("/") or any(part in ("", ".", "..") for part in value.split("/")[1:]):
            raise ValueError("SSH storage requires an absolute directory below /")
        BackendPath(tuple(value.split("/")[1:]))
        return value
