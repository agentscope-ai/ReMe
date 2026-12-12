"""File tool policies and storage binding."""

from pydantic import Field
from .python_execution import PythonConfig
from .shell import EngineConfig, ShellLimits, ShellSyntax, StrictModel


class FileSystemConfig(StrictModel):
    storage: str = Field(default="local", min_length=1)
    read_only: bool = False
    commands: list[str] | None = None
    engine: EngineConfig = Field(default_factory=EngineConfig)
    shell: ShellSyntax = Field(default_factory=ShellSyntax)
    python: PythonConfig = Field(default_factory=PythonConfig)
    limits: ShellLimits = Field(default_factory=ShellLimits)
