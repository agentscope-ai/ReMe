"""Compare daily Markdown versions and deliver changes to memory tasks."""

import asyncio
from datetime import datetime, timezone
from hashlib import sha256

from .base import read_connector_control
from ..base import BaseAgentStep
from ....core.registry import R
from ....schema import Event
from ....schema.proactive_agent import validate_runtime_names
from ....schema.proactive_trace import SourceRef
from ....utils.async_utils import complete_in_thread
from ....utils.files.path_lock import get_path_lock
from ....utils.files.workspace_files import WorkspaceFiles


@R.register("daily_memory_step")
class DailyMemoryStep(BaseAgentStep):
    """Checkpoint admission only; each recipient's Inbox owns processing retries."""

    source = "daily_memory"

    def __init__(self, connector_job, runtime_names, **kwargs):
        super().__init__(**kwargs)
        self.connector_job = connector_job
        self.runtime_names = validate_runtime_names(runtime_names)

    def scan(self, files):
        """Read versions without loading note bodies or following symlinks."""
        root = files.path(self.config_value("daily_dir"))
        self.require_paths(root)
        return {
            path.relative_to(files.workspace).as_posix(): files.checked(path).stat().st_mtime_ns
            for path in sorted(root.rglob("*.md"))
            if path.is_file()
        }

    async def execute(self):
        files = WorkspaceFiles(self.workspace_path)
        snapshot_path = files.path(f"{self.config_value('metadata_dir')}/memory_dream.json")
        self.require_paths(snapshot_path, files.path(self.config_value("reme_agent_dir")))
        async with await get_path_lock(snapshot_path):
            control = await read_connector_control(self, self.connector_job)
            targets = control.get("runtime_names", self.runtime_names)
            if not control["enabled"] or not targets:
                self.context.response.answer = {"queued": 0, "skipped": "paused or no recipients"}
                return self.context.response
            for name in targets:
                if (await self.agent_manager.definition(name)).agent_type != "event":
                    raise ValueError("Daily memory recipients must be event-triggered tasks")
            previous = await asyncio.to_thread(files.read_json, snapshot_path, {})
            if not isinstance(previous, dict) or any(
                not isinstance(path, str) or type(version) is not int for path, version in previous.items()
            ):
                raise ValueError("Invalid daily memory snapshot")
            current = await asyncio.to_thread(self.scan, files)
            changed = [path for path, version in current.items() if previous.get(path) != version]
            source = SourceRef(
                source_id=f"preset:{self.connector_job}",
                name=control.get("name", "Daily memory"),
                trigger_type="event",
            )
            for offset in range(0, len(changed), 20):
                batch = changed[offset : offset + 20]
                events = [
                    Event(
                        id="daily-" + sha256(f"{path}\0{current[path]}".encode()).hexdigest(),
                        event_ts=datetime.fromtimestamp(current[path] / 1_000_000_000, timezone.utc),
                        source="daily_memory",
                        description="Daily Markdown was added or modified; read its current contents.",
                        paths=[path],
                        metadata={"mtime_ns": current[path]},
                    )
                    for path in batch
                ]
                for name in targets:
                    await self.agent_manager.append_events(name, events, source_ref=source)
                previous.update({path: current[path] for path in batch})
                await complete_in_thread(files.write_json, snapshot_path, previous)
            # Removed sources only leave the snapshot; user memory is never deleted here.
            await complete_in_thread(files.write_json, snapshot_path, current)
        self.context.response.answer = {"scanned": len(current), "queued": len(changed), "runtime_names": targets}
        return self.context.response
