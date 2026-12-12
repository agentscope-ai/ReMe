"""Ordinary file operations."""

from ...core.registry import R
from ...schema.shell import (
    EditRequest,
    PatchRequest,
    ReadRequest,
    ViewImageRequest,
    WriteRequest,
)
from ._base import FileSystemStep


@R.register("fs_read_step")
class ReadStep(FileSystemStep):
    operation, request_model = "read", ReadRequest


@R.register("fs_write_step")
class WriteStep(FileSystemStep):
    operation, request_model = "write", WriteRequest


@R.register("fs_edit_step")
class EditStep(FileSystemStep):
    operation, request_model = "edit", EditRequest


@R.register("fs_apply_patch_step")
class PatchStep(FileSystemStep):
    operation, request_model = "apply_patch", PatchRequest


@R.register("fs_view_image_step")
class ViewImageStep(FileSystemStep):
    operation, request_model = "view_image", ViewImageRequest
