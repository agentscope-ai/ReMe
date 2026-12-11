"""Create, replace, or append authorized file text."""

from ...core.registry import R
from ...schema.shell import WriteRequest
from ._base import FileSystemStep


@R.register("file_system_write_step")
class WriteStep(FileSystemStep):
    operation, request_model = "write", WriteRequest
