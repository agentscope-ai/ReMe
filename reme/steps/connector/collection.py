"""Restrict workspace access before collecting from a configured source."""

from ...components.connector import BaseConnector
from ...core.dependencies import Ref
from ...core.registry import R
from ...enumeration import ComponentEnum
from ..file_system._base import FileSystemStep


@R.register("collect_connector_step")
class CollectConnectorStep(FileSystemStep):
    config_keys = frozenset()
    connector = Ref(BaseConnector, ComponentEnum.CONNECTOR)

    def configured_scope(self, options):
        return self.connector.scope

    async def execute(self):
        if not self.kwargs.get("connector"):
            raise ValueError("A configured connector is required")
        if self.connector.store.file_system is not self.file_system:
            raise ValueError("Connector and Step must share the configured file system")
        if self.connector.requires_full_workspace and self.context.get("_allowed_paths") is not None:
            raise PermissionError("Message collection requires a full workspace")
        response = self.context.response
        response.answer = await self.connector.collect(await self.request_scope())
        response.success = not response.answer.get("failed_files")
        return response
