"""Delegate retention to the configured workspace store."""

from reme_app import Ref, register
from reme.plugins.file_system.steps import FileSystemStep

from ..components.resource_store.base import BaseResourceStore


@register("cleanup_resource_step")
class CleanupResourceStep(FileSystemStep):
    store = Ref(BaseResourceStore)

    def configured_scope(self, options):
        return self.store.scope

    async def execute(self, ctx):
        self.ctx = ctx
        if self.store.file_system is not self.file_system:
            raise ValueError("Store and Step must share the configured file system")
        scope = await self.request_scope()
        for grant in self.store.scope.write_paths:
            scope.require(grant.path, write=True)
        deleted = ctx.values.setdefault("deleted", [])
        deleted.extend(await self.store.cleanup(scope))
        return {"deleted": deleted}
