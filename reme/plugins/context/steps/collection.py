"""Restrict workspace access before collecting from a configured source."""

from reme.app import FlowError, Ref, register
from reme.plugins.file_system.steps._base import FileSystemStep

from ..components.connector import BaseConnector


@register("collect_connector_step")
class CollectConnectorStep(FileSystemStep):
    connector = Ref(BaseConnector)

    def configured_scope(self, options):
        return self.connector.scope

    async def execute(self, ctx):
        self.ctx = ctx
        if self.connector.store.file_system is not self.file_system:
            raise ValueError("Connector and Step must share the configured file system")
        if self.connector.requires_full_workspace and self.allowed_paths is not None:
            raise FlowError("forbidden", "Message collection requires a full workspace")
        try:
            result = await self.connector.collect(await self.request_scope())
        except ValueError as exc:
            raise FlowError("collection_failed", str(exc)) from exc
        if result.get("failed_files"):
            ctx.metadata["collection"] = result
            raise FlowError("collection_failed")
        return result
