"""Poll one configured, trusted native log root."""

from ...components.connector import BaseHarnessAgentWatcher
from ...components.file_system import CallScope
from ...components.inbox import HarnessInbox
from ...core.dependencies import Ref
from ...core.registry import R
from ...enumeration import ComponentEnum
from ...schema.file_path import RemePath
from ..file_system._base import FileSystemStep


@R.register("harness_watch_step")
class HarnessWatchStep(FileSystemStep):
    connector = Ref(BaseHarnessAgentWatcher, ComponentEnum.CONNECTOR)

    def configured_scope(self, options):
        root = RemePath.from_relative(self.config_value("resource_dir"))
        self.folders = [root.child(self.connector.backend), root.child("images")]
        return CallScope(self.folders, self.folders)

    async def execute(self):
        if not self.kwargs.get("connector"):
            raise ValueError("A session watcher is required")
        if self.connector.file_system is not self.file_system or any(
            not isinstance(box, HarnessInbox) or box.file_system is not self.file_system
            for box in self.connector.recipients
        ):
            raise ValueError("Watcher and recipients must share the configured filesystem")
        # An initialized reader can poll without opening the destination first.
        scope = await self.request_scope()
        for path in self.folders:
            scope.require(path, write=True)
        response = self.context.response
        async with self.app_context.job_guard("context.resources"):
            response.answer = await self.connector.watch(scope)
        response.success = not response.answer["failed_files"]
        return response
