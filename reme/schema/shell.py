"""Public requests, results, and strictly validated FileSystem settings."""

from typing import Literal

from pydantic import Field, field_validator

from ..core.execution import tool_text
from .common import PositiveInt, StrictModel, Timeout
from .file_path import RemeUri


def command_name(name: str) -> str:
    """Both interpreter spellings refer to one sandbox and one permission."""
    return "python" if name == "python3" else name


class ViewImageRequest(StrictModel):
    path: RemeUri = Field(
        description="Full remefs:// URI.", json_schema_extra={"description_zh": "完整的 remefs:// URI。"}
    )
    detail: Literal["high", "original"] = Field(
        default="high",
        description="Omit for the default preview. Use original only when the preview lacks detail.",
        json_schema_extra={"description_zh": "默认预览时可省略，细节看不清时再选 original。"},
    )


class ViewImageResult(StrictModel):
    image_url: str
    width: PositiveInt
    height: PositiveInt


class PatchRequest(StrictModel):
    patch: str = Field(
        min_length=1,
        description="Raw multiline patch including both boundary lines. Omit CLI and Markdown wrappers.",
        json_schema_extra={"description_zh": "传入包含起止标记的多行补丁原文，省略外层 CLI 命令和 Markdown 代码围栏。"},
    )


class ShellRequest(StrictModel):
    cmd: str = Field(
        min_length=1,
        description="Pass the command or multiline script directly, without the outer reme shell invocation.",
        json_schema_extra={"description_zh": "直接传入命令或多行脚本，省略外层的 reme shell。"},
    )
    execution_timeout: Timeout | None = Field(
        default=None,
        description="Execution timeout in seconds. Omit to use the service default.",
        json_schema_extra={"description_zh": "本次执行的超时时间，单位为秒。省略时使用服务默认值。"},
    )

    @field_validator("cmd")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("cmd must not be blank")
        return value


class MutationResult(StrictModel):
    changed_paths: list[RemeUri]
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
