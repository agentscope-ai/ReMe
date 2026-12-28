"""File tool policies and storage binding."""

from pydantic import Field, model_validator

from reme.app import Settings
from reme.core.schema.validation import PositiveInt, StrictModel, Timeout


class EngineConfig(StrictModel):
    max_workers: PositiveInt = 2
    max_pending_steps: PositiveInt = 16
    limits: dict[str, PositiveInt] = Field(default_factory=dict)
    operations: dict[str, PositiveInt] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_driver(self):
        if self.max_pending_steps < self.max_workers:
            raise ValueError("max_pending_steps must cover all workers")
        return self


class FileLimits(StrictModel):
    default_timeout: Timeout = 30
    max_timeout: Timeout = 60
    max_concurrent_calls: PositiveInt = 4
    max_cmd_bytes: PositiveInt = 32768
    max_commands: PositiveInt = 256
    max_pipeline_stages: PositiveInt = 8
    display_bytes: PositiveInt = 65536
    max_file_bytes: PositiveInt = 8388608
    max_total_read_bytes: PositiveInt = 33554432
    max_total_write_bytes: PositiveInt = 33554432
    max_pipe_bytes: PositiveInt = 8388608
    max_redirect_bytes: PositiveInt = 8388608
    max_entries: PositiveInt = 10000
    max_visited_files: PositiveInt = 2000
    max_depth: PositiveInt = 32
    max_loop_iterations: PositiveInt = 1000
    max_loop_depth: PositiveInt = 4
    max_xargs_items: PositiveInt = 10000
    max_xargs_batch_args: PositiveInt = 128
    max_xargs_arg_bytes: PositiveInt = 32768

    @model_validator(mode="after")
    def valid_limits(self):
        if self.default_timeout > self.max_timeout:
            raise ValueError("inconsistent operation limits")
        return self


class PythonConfig(StrictModel):
    max_memory_bytes: PositiveInt = 256 * 1024 * 1024
    max_code_bytes: PositiveInt = 65536
    max_rpc_calls: PositiveInt = 1000


class FileSystemConfig(Settings, strict=True):
    read_only: bool = False
    commands: list[str] | None = None
    engine: EngineConfig = Field(default_factory=EngineConfig)
    enable_for: bool = True
    python: PythonConfig = Field(default_factory=PythonConfig)
    limits: FileLimits = Field(default_factory=FileLimits)
