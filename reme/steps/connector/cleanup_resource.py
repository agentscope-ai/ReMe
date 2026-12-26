"""Delegate retention to the configured workspace store."""

from ...components.connector import BaseResourceStore
from ...core.dependencies import Ref
from ...core.registry import R
from ...enumeration import ComponentEnum
from ..file_system._base import FileSystemStep


@R.register("cleanup_resource_step")
class CleanupResourceStep(FileSystemStep):
    config_keys = frozenset()
    store = Ref(BaseResourceStore, ComponentEnum.RESOURCE_STORE)

    def configured_scope(self, options):
        return self.store.scope

    async def execute(self):
        response = self.context.response
        if not response.success:
            return
        if self.store.file_system is not self.file_system:
            raise ValueError("Store and Step must share the configured file system")
        scope = await self.request_scope()
        for grant in self.store.scope.write_paths:
            scope.require(grant.path, write=True)
        deleted = await self.store.cleanup(scope)
        if not response.answer:
            response.answer = {"deleted": []}
        response.answer["deleted"].extend(deleted)
        return response
