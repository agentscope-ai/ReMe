"""A private queue rooted in the owning agent's ReMeFS directory."""

import asyncio

from reme.plugins.file_system.runtime.records import writable


class BaseInbox:
    records_name = None

    def __init__(self, *, root, file_system, wake):
        self.root = root
        self.file_system = file_system
        self.wake = wake
        self.mutex = asyncio.Lock()
        self.state_path = root.child("inbox.json")
        self.records_dir = root.child(self.records_name) if self.records_name else None
        self.scope = writable(self.state_path, self.records_dir) if self.records_dir else writable(self.state_path)

    async def start(self):
        async with self.files() as files:
            await files.mkdir(self.records_dir or self.root, parents=True)

    def files(self):
        return self.file_system.files(scope=self.scope)
