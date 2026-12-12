"""Isolated Python orchestration requests and trusted execution settings."""

from pydantic import Field, field_validator

from .shell import (
    EditRequest,
    PatchRequest,
    PositiveInt,
    ReadRequest,
    ShellResult,
    StrictModel,
    Timeout,
    ViewImageRequest,
    WriteRequest,
)

FILE_TOOL_REQUESTS = {
    "read": ReadRequest,
    "write": WriteRequest,
    "edit": EditRequest,
    "apply_patch": PatchRequest,
    "view_image": ViewImageRequest,
}


FILE_METHODS = {*FILE_TOOL_REQUESTS, "ls", "stat", "find", "command", "read_bytes", "write_bytes", "grep"}


class PythonRequest(StrictModel):
    code: str = Field(min_length=1)
    execution_timeout: Timeout | None = None

    @field_validator("code")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("code must not be blank")
        return value


class PythonResult(ShellResult):
    """Shell-compatible result of a Python subprocess."""


class PythonConfig(StrictModel):
    max_memory_bytes: PositiveInt = 256 * 1024 * 1024
    max_code_bytes: PositiveInt = 65536
    exposed_ops: list[str] = Field(default_factory=lambda: sorted(FILE_METHODS))
    max_rpc_calls: PositiveInt = 1000

    @field_validator("exposed_ops")
    @classmethod
    def known_operations(cls, values):
        if unknown := set(values).difference(FILE_METHODS):
            raise ValueError(f"unknown python.exposed_ops: {sorted(unknown)}")
        return values
