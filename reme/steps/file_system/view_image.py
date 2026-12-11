"""Prepare an authorized workspace image for visual inspection."""

from ...core.registry import R
from ...schema.shell import ViewImageRequest
from ._base import FileSystemStep


@R.register("fs_view_image_step")
class ViewImageStep(FileSystemStep):
    operation, request_model = "view_image", ViewImageRequest
