"""File tool policies and storage binding."""

from pydantic import Field

from ..app import Settings
from .python_execution import PythonConfig
from .shell import EngineConfig, FileLimits


class FileSystemConfig(Settings, strict=True):
    read_only: bool = False
    commands: list[str] | None = None
    engine: EngineConfig = Field(default_factory=EngineConfig)
    enable_for: bool = True
    python: PythonConfig = Field(default_factory=PythonConfig)
    limits: FileLimits = Field(default_factory=FileLimits)
