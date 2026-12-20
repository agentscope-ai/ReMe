"""File tool policies and storage binding."""

from pydantic import Field
from .python_execution import PythonConfig
from .common import StrictModel
from .shell import EngineConfig, FileLimits


class FileSystemConfig(StrictModel):
    storage: str = Field(default="local", min_length=1)
    read_only: bool = False
    commands: list[str] | None = None
    engine: EngineConfig = Field(default_factory=EngineConfig)
    enable_for: bool = True
    python: PythonConfig = Field(default_factory=PythonConfig)
    limits: FileLimits = Field(default_factory=FileLimits)
