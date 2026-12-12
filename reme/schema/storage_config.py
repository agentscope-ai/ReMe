"""Storage backend configuration."""

from pathlib import PureWindowsPath
from pydantic import field_validator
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
