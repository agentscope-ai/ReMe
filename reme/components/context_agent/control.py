"""The per-agent switch and the current tool invocation."""

import asyncio
import json

from ..file_system.records import existing, save, writable


class Control:
    def __init__(self, inbox):
        self.file_system = inbox.file_system
        self.path = inbox.root.child("control.json")
        self.scope = writable(self.path)
        self.lock = asyncio.Lock()
        self.running = None
        self.enabled = True

    async def load(self):
        async with self.file_system.files(scope=self.scope) as files:
            blob = await existing(files, self.path)
            if blob:
                self.enabled = json.loads(blob.data)["enabled"]

    async def switch(self, enabled):
        async with self.lock:
            if enabled == self.enabled:
                return
            async with self.file_system.files(scope=self.scope) as files:
                await save(files, self.path, {"enabled": enabled}, await existing(files, self.path))
            self.enabled = enabled
            task = self.running
            if task and not enabled:
                task.cancel()
        if task and not enabled:
            await asyncio.gather(task, return_exceptions=True)


def current_run(step):
    name = step.context.get("_context_agent")
    if name is None:
        return None
    # Native SDK callbacks can arrive on a different thread. A name alone must
    # never let a delayed callback from an old run attach to a newer batch.
    agent = step.app_context.components.get("context_agent", {}).get(name)
    run = agent.active if agent else None
    if run is None or run.run_id != step.context.get("_context_run_id"):
        raise PermissionError("Inactive context task")
    run.validate()
    return run
