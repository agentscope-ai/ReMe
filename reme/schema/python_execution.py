"""Isolated Python orchestration requests and trusted execution settings."""

from pydantic import Field, field_validator

from .common import PositiveInt, StrictModel, Timeout


class PythonRequest(StrictModel):
    code: str = Field(min_length=1)
    execution_timeout: Timeout | None = None

    @field_validator("code")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("code must not be blank")
        return value


class PythonConfig(StrictModel):
    max_memory_bytes: PositiveInt = 256 * 1024 * 1024
    max_code_bytes: PositiveInt = 65536
    max_rpc_calls: PositiveInt = 1000
