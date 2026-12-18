"""A recipient owns one private, scoped directory on the configured file system."""

import asyncio
import json
from hashlib import sha256

from ...constants import INBOX_DIR
from ...core.component import BaseComponent
from ...enumeration import ComponentEnum
from ...schema.file_path import RemePath
from ..file_system import BaseFileSystem
from ..file_system.records import update_json, writable


class BaseInbox(BaseComponent):
    component_type = ComponentEnum.INBOX
    rebuild_on_dependency_change = True
    separate_records = True

    def __init__(self, *, file_system="default", **kwargs):
        super().__init__(**kwargs)
        self.file_system = self.bind(file_system, BaseFileSystem, optional=False)
        # agent_dir is reserved for native SDK files on the host.
        self.root = RemePath((INBOX_DIR, self.name))
        self.state_path = self.root.child("inbox.json")
        self.records_dir = self.root.child("inbox")
        self.scope = writable(self.state_path, self.records_dir) if self.separate_records else writable(self.state_path)
        self.mutex = asyncio.Lock()

    async def _start(self):
        async with self.files() as files:
            await files.mkdir(self.records_dir if self.separate_records else self.root, parents=True)

    def files(self):
        return self.file_system.files(scope=self.scope)

    async def update(self, path, change):
        async with self.mutex, self.files() as files:
            return await update_json(files, path, change)

    async def update_record(self, key, change):
        return await self.update(self.records_dir.child(key + ".json"), change)

    async def records(self, prefix):
        async with self.files() as files:
            return [
                json.loads(await files.collect(entry.path))
                async for entry in files.iterdir(self.records_dir)
                if entry.kind == "file" and entry.path.name.startswith(prefix) and entry.path.name.endswith(".json")
            ]

    @staticmethod
    def key(prefix, source, dedup_key):
        if not source or not isinstance(dedup_key, str) or not dedup_key.strip():
            raise ValueError("A source and stable dedup_key are required")
        return prefix + sha256(json.dumps([source, dedup_key]).encode()).hexdigest()

    def wake(self):
        if self.app_context:
            events = self.app_context.metadata.get("cron.wake_events", {})
            for event in events.get(f"inbox.{self.name}", ()):
                event.set()
