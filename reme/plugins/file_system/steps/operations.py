"""Ordinary file operations."""

from reme_app import register
from reme.plugins.file_system.schema.shell import PatchRequest, ViewImageRequest

from .base import FileSystemStep


@register("fs_apply_patch_step")
class PatchStep(FileSystemStep):
    input_model = PatchRequest
    operation = "apply_patch"


@register("fs_view_image_step")
class ViewImageStep(FileSystemStep):
    input_model = ViewImageRequest
    operation = "view_image"
