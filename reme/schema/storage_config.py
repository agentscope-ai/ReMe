"""Storage backend configuration."""

from pathlib import PureWindowsPath
from pydantic import Field, field_validator
from .file_path import BackendPath
from .shell import StrictModel, PositiveInt


def workspace_relative(value):
    if value.startswith(("/", "~")) or PureWindowsPath(value).anchor:
        raise ValueError("storage location must be workspace-relative")
    if value != ".":
        BackendPath(tuple(value.split("/")))
    return value


class StorageConfig(StrictModel):
    max_concurrent_operations: PositiveInt = 16


class LocalStorageConfig(StorageConfig):
    path: str = "."

    _relative_path = field_validator("path")(workspace_relative)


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
