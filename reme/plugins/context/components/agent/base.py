"""Agents own their private ReMeFS directories and inboxes."""

from reme_app import Ref
from reme.core import BaseComponent
from reme.core.workspace.directories import INBOX_DIR
from reme.core.schema.file_path import RemePath, validate_portable_filename
from reme.plugins.file_system import FileSystem

from ..inbox.base import BaseInbox


class BaseAgent(BaseComponent):
    component_type = "context_agent"
    file_system = Ref(FileSystem)
    inbox_class: type[BaseInbox]

    def _init(self):
        validate_portable_filename(self.name)
        self.root = RemePath((INBOX_DIR, self.name))

    def wake(self):
        if self.app:
            self.app.events.publish(f"inbox.{self.name}")

    def create_inbox(self):
        return self.inbox_class(root=self.root, file_system=self.file_system, wake=self.wake)

    async def _start(self):
        self.inbox = self.create_inbox()
        await self.inbox.start()
