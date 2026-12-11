"""Read authorized file text through the shared FileSystem."""

from ...core.registry import R
from ...schema.shell import ReadRequest
from ._base import FileSystemStep


@R.register("file_system_read_step")
class ReadStep(FileSystemStep):
    operation, request_model = "read", ReadRequest
