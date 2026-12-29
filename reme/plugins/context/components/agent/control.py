"""Persistent settings and in-flight work owned by a background agent."""

import asyncio

from reme.plugins.file_system.runtime.records import existing, update_json, writable


class AgentControl:
    """Serialize agent.json changes with batch selection and cancellation."""

    def __init__(self, root, file_system, settings_model):
        self.file_system = file_system
        self.path = root.child("agent.json")
        self.scope = writable(self.path)
        self.lock = asyncio.Lock()
        self.running = None
        self.stopping = None
        self.settings_model = settings_model
        self.settings = self.settings_model()

    @property
    def enabled(self) -> bool:
        return self.settings.enabled

    async def load(self):
        async with self.file_system.files(scope=self.scope) as files:
            blob = await existing(files, self.path)
            if blob:
                self.settings = self.settings_model.model_validate_json(blob.data)

    async def update_locked(self, change):
        """With the control lock held, publish settings only after a versioned write succeeds."""

        def apply(record):
            settings = self.settings_model.model_validate(record)
            change(settings)
            updated = self.settings_model.model_validate(settings.model_dump())
            record.update(updated.model_dump())
            return updated

        async with self.file_system.files(scope=self.scope) as files:
            self.settings = await update_json(files, self.path, apply)

    async def switch(self, enabled):
        def change(settings):
            settings.enabled = enabled

        async with self.lock:
            await self.update_locked(change)
            if enabled or self.running is None:
                return
            task = self.running
            cancel = self.stopping is not task
            self.stopping = task
        # A subsequent enable must not change why this particular task stopped.
        if cancel:
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
