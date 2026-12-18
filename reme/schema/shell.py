"""Public requests, results, and strictly validated FileSystem settings."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..utils.execution import tool_text
from .file_path import RemeUri

PositiveInt = Annotated[int, Field(strict=True, gt=0)]
NonnegativeInt = Annotated[int, Field(strict=True, ge=0)]
Timeout = Annotated[float, Field(strict=True, gt=0, allow_inf_nan=False)]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class ViewImageRequest(StrictModel):
    path: RemeUri
    detail: Literal["high", "original"] = "high"


class ViewImageResult(StrictModel):
    image_url: str
    width: PositiveInt
    height: PositiveInt


class ReadRequest(StrictModel):
    path: RemeUri
    start_line: PositiveInt = 1
    end_line: PositiveInt | None = None

    @model_validator(mode="after")
    def valid_range(self):
        if self.end_line is not None and self.end_line < self.start_line:
            raise ValueError("end_line must be >= start_line")
        return self


class WriteRequest(StrictModel):
    path: RemeUri
    content: str
    mode: Literal["create", "replace", "append"] = "create"
    expected_version: str | None = None


class PatchRequest(StrictModel):
    patch: str = Field(min_length=1)


class EditRequest(StrictModel):
    path: RemeUri
    old: str = Field(min_length=1)
    new: str
    replace_all: bool = False
    count: PositiveInt | None = None
    expected_version: str | None = None

    @model_validator(mode="after")
    def valid_count(self):
        if self.replace_all and self.count is not None:
            raise ValueError("replace_all and count cannot be combined")
        return self


class ShellRequest(StrictModel):
    cmd: str = Field(min_length=1)
    execution_timeout: Timeout | None = None

    @field_validator("cmd")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("cmd must not be blank")
        return value


class ReadResult(StrictModel):
    path: RemeUri
    content: str
    encoding: str
    version: str | None
    truncated: bool = False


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
    backend: Literal["rust"] = "rust"
    max_workers: PositiveInt = 2
    max_pending_steps: PositiveInt = 16
    max_streams: PositiveInt = 16
    input_chunk_bytes: PositiveInt = 65536
    output_chunk_bytes: PositiveInt = 65536
    max_state_bytes: PositiveInt = 16777216
    max_total_state_bytes: PositiveInt = 67108864
    work_per_step: PositiveInt = 20000

    @model_validator(mode="after")
    def valid_limits(self):
        if self.max_pending_steps < self.max_workers or self.max_total_state_bytes < self.max_state_bytes:
            raise ValueError("inconsistent engine limits")
        if max(self.input_chunk_bytes, self.output_chunk_bytes) > 65536:
            raise ValueError("native chunks must be <= 65536 bytes")
        return self

    def native_limits(self):
        return self.model_dump(exclude={"backend", "max_workers", "max_pending_steps"})


class ShellLimits(StrictModel):
    default_timeout: Timeout = 30
    max_timeout: Timeout = 60
    max_concurrent_calls: PositiveInt = 4
    max_cmd_bytes: PositiveInt = 32768
    max_commands: PositiveInt = 256
    max_pipeline_stages: PositiveInt = 8
    max_output_bytes: PositiveInt = 65536
    max_file_bytes: PositiveInt = 8388608
    max_total_read_bytes: PositiveInt = 33554432
    max_total_write_bytes: PositiveInt = 33554432
    max_pipe_bytes: PositiveInt = 8388608
    max_record_bytes: PositiveInt = 262144
    max_sort_bytes: PositiveInt = 4194304
    max_sort_records: PositiveInt = 50000
    max_pattern_bytes: PositiveInt = 4096
    max_diff_bytes: PositiveInt = 2097152
    max_diff_lines: PositiveInt = 20000
    max_redirect_bytes: PositiveInt = 8388608
    max_entries: PositiveInt = 10000
    max_visited_files: PositiveInt = 2000
    max_depth: PositiveInt = 32
    max_loop_iterations: PositiveInt = 1000
    max_loop_depth: PositiveInt = 4
    max_xargs_items: PositiveInt = 10000
    max_xargs_batch_args: PositiveInt = 128
    max_xargs_arg_bytes: PositiveInt = 32768
    max_multi_inputs: PositiveInt = 16
    max_program_bytes: PositiveInt = 32768
    max_program_instructions: PositiveInt = 10000
    max_vm_steps: PositiveInt = 1000000
    max_vm_stack: PositiveInt = 256
    max_value_depth: PositiveInt = 64
    max_json_value_bytes: PositiveInt = 2097152
    max_generated_records: PositiveInt = 10000
    max_numeric_digits: PositiveInt = 1024
    max_format_width: PositiveInt = 4096

    @model_validator(mode="after")
    def valid_limits(self):
        if self.default_timeout > self.max_timeout or self.max_vm_stack > 512 or self.max_value_depth > 128:
            raise ValueError("inconsistent operation limits")
        return self


class ShellSyntax(StrictModel):
    enable_for: bool = True
