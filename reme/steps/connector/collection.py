"""Poll one configured source, with no caller-supplied destination."""

from ...components.connector import BaseConnector, SnapshotConnector
from ...components.file_system.records import writable
from ...components.inbox import MessageInbox
from ...core.dependencies import Ref
from ...core.registry import R
from ...enumeration import ComponentEnum
from ..file_system._base import FileSystemStep


@R.register("collect_connector_step")
class CollectConnectorStep(FileSystemStep):
    config_keys = FileSystemStep.config_keys | {"page_size"}
    connector = Ref(BaseConnector, ComponentEnum.CONNECTOR)
    inbox = Ref(MessageInbox, ComponentEnum.INBOX, optional=True)

    def configured_scope(self, options):
        self.folder = self.app_context.app_config.workspace_path("resource_dir").child(self.connector.name)
        return writable(self.folder)

    async def execute(self):
        if not self.kwargs.get("connector"):
            raise ValueError("A configured connector is required")
        response = self.context.response
        if isinstance(self.connector, SnapshotConnector):
            scope = await self.request_scope()
            scope.require(self.folder, write=True)
            async with self.file_system.files(scope=scope) as files:
                items = await self.connector.collect(files, self.folder)
            response.answer = {"created": len(items), "items": items}
        else:
            if not self.kwargs.get("inbox") or self.context.get("_allowed_paths") is not None:
                raise PermissionError("Message collection requires a configured inbox and full workspace")
            count = await self.inbox.collect(self.connector, page_size=self.kwargs.get("page_size"))
            response.answer = {"created": count}
        return response
