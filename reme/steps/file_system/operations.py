"""Ordinary file operations."""

from ...core.registry import R
from ._base import FileSystemStep


@R.register("fs_apply_patch_step")
class PatchStep(FileSystemStep):
    operation = "apply_patch"


@R.register("fs_view_image_step")
class ViewImageStep(FileSystemStep):
    operation = "view_image"
