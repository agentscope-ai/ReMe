"""Paths selected by the caller of a local file transfer tool."""

from pydantic import BaseModel, ConfigDict, Field

# The caller selects disk paths. These Jobs only receive a scoped byte channel.
FILE_TRANSFER_JOBS = {"file-system.upload": "upload", "file-system.download": "download"}


class TransferRequest(BaseModel):
    """The client owns the disk path and the server owns the ReMe URI."""

    model_config = ConfigDict(extra="forbid", strict=True)

    local_path: str = Field(min_length=1)
    remefs_path: str = Field(pattern="^remefs://")
    overwrite: bool = False
