"""Ordinary file operations."""

from ...core.registry import R
from ._base import FileSystemStep


@R.register("fs_read_step")
class ReadStep(FileSystemStep):
    operation = "read"


@R.register("fs_write_step")
class WriteStep(FileSystemStep):
    operation = "write"


@R.register("fs_edit_step")
class EditStep(FileSystemStep):
    operation = "edit"


@R.register("fs_apply_patch_step")
class PatchStep(FileSystemStep):
    operation = "apply_patch"


@R.register("fs_view_image_step")
class ViewImageStep(FileSystemStep):
    operation = "view_image"
