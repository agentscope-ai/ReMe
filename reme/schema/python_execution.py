"""Isolated Python orchestration requests and trusted execution settings."""

from pydantic import Field, field_validator

from .shell import PositiveInt, ShellResult, StrictModel, Timeout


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
    pass


class PythonConfig(StrictModel):
    enabled: bool = False
    executable: str | None = None
    max_code_bytes: PositiveInt = 65536
    exposed_ops: list[str] = Field(
        default_factory=lambda: [
            "read",
            "write",
            "edit",
            "stat",
            "ls",
            "find",
            "rg",
            "mkdir",
            "cp",
            "mv",
            "rm",
            "tree",
            "head",
            "tail",
            "diff",
        ]
    )
    max_rpc_calls: PositiveInt = 1000
    max_rpc_in_flight: PositiveInt = 1
    max_rpc_control_bytes: PositiveInt = 65536
    max_rpc_chunk_bytes: PositiveInt = 262144
