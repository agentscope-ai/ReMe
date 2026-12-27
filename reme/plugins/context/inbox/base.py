"""A recipient owns one private, scoped directory on the configured file system."""

import asyncio

from reme.app import Ref
from reme.constants import INBOX_DIR
from reme.core.component import BaseComponent
from reme.enumeration import ComponentEnum
from reme.plugins.file_system import FileSystem
from reme.plugins.file_system.records import writable
from reme.schema.context import AgentSettings
from reme.schema.file_path import (
    RemePath,
    portable_filename_key,
    validate_portable_filename,
)


class BaseInbox(BaseComponent):
    component_type = ComponentEnum.INBOX
    file_system = Ref(FileSystem)
    records_name = None

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.mutex = asyncio.Lock()
        validate_portable_filename(self.name)
        self._directory = self.name.rpartition(".")[2] if "." in self.backend else self.name
        validate_portable_filename(self._directory)
        if portable_filename_key(self._directory) == "plugin":
            raise ValueError(f"Reserved inbox name: {self.name!r}")

    def _configure_paths(self):
        # agent_dir is reserved for native SDK files on the host.
        self.control_model = AgentSettings
        self.plugin_owned = False
        if self.app:
            agent = self.app.config.components.get(ComponentEnum.CONTEXT_AGENT, {}).get(self.name)
            if agent:
                backend = self.app.registry.get(ComponentEnum.CONTEXT_AGENT, agent.backend)
                if backend is not None:
                    self.plugin_owned = getattr(backend, "plugin_owned", False)
                    self.control_model = backend.control_model
        root = RemePath((INBOX_DIR, "plugin")) if self.plugin_owned else RemePath((INBOX_DIR,))
        self.root = root.child(self._directory)
        self.state_path = self.root.child("inbox.json")
        self.records_dir = self.root.child(self.records_name) if self.records_name else None
        self.scope = writable(self.state_path, self.records_dir) if self.records_dir else writable(self.state_path)

    async def _start(self):
        self._configure_paths()
        async with self.files() as files:
            await files.mkdir(self.records_dir or self.root, parents=True)

    def files(self):
        return self.file_system.files(scope=self.scope)

    def wake(self):
        if self.app:
            self.app.events.publish(f"inbox.{self.name}")
