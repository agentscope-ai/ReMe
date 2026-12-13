"""Paths selected by the caller of a local file transfer tool."""

from pydantic import BaseModel, ConfigDict, Field


class TransferRequest(BaseModel):
    """The client owns the disk path and the server owns the ReMe URI."""

    model_config = ConfigDict(extra="forbid", strict=True)

    local_path: str = Field(min_length=1, description="Absolute file or directory path on the agent machine.")
    remefs_path: str = Field(pattern="^remefs://", description="Full file or directory URI in ReMe.")
    overwrite: bool = Field(default=False, description="Allow replacing different files at the destination.")
