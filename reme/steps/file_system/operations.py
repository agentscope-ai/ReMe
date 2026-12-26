"""Ordinary file operations."""

from ...components.context_agent import ContextRun
from ...core.registry import R
from ...schema.file_system import FileSystemError
from ._base import FileSystemStep


@R.register("fs_apply_patch_step")
class PatchStep(FileSystemStep):
    operation = "apply_patch"


@R.register("fs_view_image_step")
class ViewImageStep(FileSystemStep):
    operation = "view_image"

    async def invoke(self, payload, scope):
        run = ContextRun.current(self)
        if not run:
            return await super().invoke(payload, scope)
        path = scope.require(payload["path"])
        try:
            result = await super().invoke(payload, scope)
        except FileSystemError:
            run.image_failed = True
            raise
        run.validate()
        run.viewed_images[path] = scope.image_digest
        return result
