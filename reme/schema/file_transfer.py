"""Paths selected by the caller of a local file transfer tool."""

from pydantic import BaseModel, ConfigDict, Field


class TransferRequest(BaseModel):
    """The client owns the disk path and the server owns the ReMe URI."""

    model_config = ConfigDict(extra="forbid", strict=True)

    local_path: str = Field(
        min_length=1,
        description="Absolute file or directory path on the agent machine. Avoid symlinks and .. components.",
        json_schema_extra={"description_zh": "Agent 本机文件或目录的绝对路径。路径中不能包含符号链接或 .. 路径段。"},
    )
    remefs_path: str = Field(
        pattern="^remefs://",
        description="Full file or directory URI in ReMe.",
        json_schema_extra={"description_zh": "ReMe 中的完整文件或目录 URI。"},
    )
    overwrite: bool = Field(
        default=False,
        description="Allow replacing different files at the destination.",
        json_schema_extra={"description_zh": "允许替换目标位置内容不同的文件。"},
    )
