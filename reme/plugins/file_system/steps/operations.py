"""Ordinary file operations."""

from reme.app import register
from reme.core.job_scope import current_run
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

    async def invoke(self, payload, scope):
        run = current_run(self.ctx)
        if not run:
            return await super().invoke(payload, scope)
        with run.viewing_image(scope.require(payload.path), scope.image_digest):
            return await super().invoke(payload, scope)
