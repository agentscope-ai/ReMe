"""A recipient owns one private, scoped directory on the configured file system."""

import asyncio

from ...constants import INBOX_DIR
from ...core.component import BaseComponent
from ...enumeration import ComponentEnum
from ...schema.file_path import RemePath, validate_portable_filename
from ..file_system import FileSystem
from ..file_system.records import writable


class BaseInbox(BaseComponent):
    component_type = ComponentEnum.INBOX
    rebuild_on_dependency_change = True
    records_name = None

    def __init__(self, *, file_system="default", **kwargs):
        super().__init__(**kwargs)
        self.file_system = self.bind(file_system, FileSystem, optional=False)
        # agent_dir is reserved for native SDK files on the host.
        validate_portable_filename(self.name)
        self.root = RemePath((INBOX_DIR, self.name))
        self.state_path = self.root.child("inbox.json")
        self.records_dir = self.root.child(self.records_name) if self.records_name else None
        self.scope = writable(self.state_path, self.records_dir) if self.records_dir else writable(self.state_path)
        self.mutex = asyncio.Lock()

    async def _start(self):
        async with self.files() as files:
            await files.mkdir(self.records_dir or self.root, parents=True)

    def files(self):
        return self.file_system.files(scope=self.scope)

    def wake(self):
        if self.app_context:
            self.app_context.wake(f"inbox.{self.name}")
