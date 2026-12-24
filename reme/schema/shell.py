"""Public requests, results, and strictly validated FileSystem settings."""

from typing import Literal

from pydantic import Field, field_validator, model_validator

from ..utils.execution import tool_text
from .common import PositiveInt, StrictModel, Timeout
from .file_path import RemeUri


def command_name(name: str) -> str:
    """Both interpreter spellings refer to one sandbox and one permission."""
    return "python" if name == "python3" else name


class ViewImageRequest(StrictModel):
    path: RemeUri
    detail: Literal["high", "original"] = "high"


class ViewImageResult(StrictModel):
    image_url: str
    width: PositiveInt
    height: PositiveInt


class PatchRequest(StrictModel):
    patch: str = Field(min_length=1)


class ShellRequest(StrictModel):
    cmd: str = Field(min_length=1)
    execution_timeout: Timeout | None = None

    @field_validator("cmd")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("cmd must not be blank")
        return value


class MutationResult(StrictModel):
    changed_paths: list[RemeUri]
    version: str | None = None
    atomic: bool = False


class ShellResult(StrictModel):
    images: list[ViewImageResult] = Field(default_factory=list)
    exit_code: int = 0
    stdout: str = ""
    stderr: str = ""
    truncated: bool = False
    timed_out: bool = False
    duration_ms: float = 0
    changed_paths: list[RemeUri] = Field(default_factory=list)
    stages: list[dict] = Field(default_factory=list)
    error: dict | None = None

    def render_text(self):
        # Preserve plain output on success, including warnings from earlier stages.
        if not self.exit_code and not self.stderr:
            return self.stdout
        return tool_text(vars(self))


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
