"""FileLink"""

from pydantic import BaseModel, ConfigDict, Field


class FileLink(BaseModel):
    """A workspace-relative graph edge resolved from a document link."""

    model_config = ConfigDict(extra="forbid")
    source_path: str = Field(default=..., description="source file path relative to workspace root")
    target_path: str = Field(default=..., description="target file path relative to workspace root")
    target_anchor: str | None = Field(default=None, description="Heading, block, or line anchor (text after '#')")
