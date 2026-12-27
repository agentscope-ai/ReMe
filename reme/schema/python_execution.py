"""Isolated Python orchestration requests and trusted execution settings."""

from pydantic import Field, field_validator

from .common import PositiveInt, StrictModel, Timeout


class PythonRequest(StrictModel):
    code: str = Field(
        min_length=1,
        description=(
            "Python source code with indentation preserved. Use " "print() for output. Omit CLI and Markdown wrappers."
        ),
        json_schema_extra={
            "description_zh": "直接传入 Python 源码，保留缩进，用 print() 输出结果。省略外层 CLI 命令和 Markdown 代码围栏。"
        },
    )
    execution_timeout: Timeout | None = Field(
        default=None,
        description="Execution timeout in seconds. Omit to use the service default.",
        json_schema_extra={"description_zh": "本次执行的超时时间，单位为秒。省略时使用服务默认值。"},
    )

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
