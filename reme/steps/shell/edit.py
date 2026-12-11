"""Apply a version-checked exact replacement."""

from ...core.registry import R
from ...schema.shell import EditRequest
from ._base import FileSystemStep


@R.register("file_system_edit_step")
class EditStep(FileSystemStep):
    operation, request_model = "edit", EditRequest
