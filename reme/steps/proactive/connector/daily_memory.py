"""Compare daily Markdown versions and deliver changes to memory tasks."""

import asyncio
from datetime import datetime, timezone
from hashlib import sha256
from stat import S_ISREG

from .base import read_connector_control
from ..base import BaseAgentStep
from ....core.registry import R
from ....schema import Event
from ....schema.proactive_agent import validate_runtime_names
from ....schema.proactive_runtime import validate_agent_name
from ....schema.proactive_trace import SourceRef
from ....utils.async_utils import complete_in_thread
from ....utils.files.path_lock import get_path_lock
from ....utils.files.workspace_files import WorkspaceFiles
from ....utils.proactive_record import is_date_directory


@R.register("daily_memory_step")
class DailyMemoryStep(BaseAgentStep):
    """Checkpoint admission only; each recipient's Inbox owns processing retries."""

    source = "daily_memory"

    def __init__(self, connector_job, source_runtime, runtime_names, **kwargs):
        super().__init__(**kwargs)
        self.connector_job = connector_job
        self.source_runtime = validate_agent_name(source_runtime)
        self.runtime_names = validate_runtime_names(runtime_names)

    def scan(self, files, source):
        """Read versions of regular source records without opening their contents."""
        root = files.path(self.config_value("daily_dir"))
        self.require_paths(root)
        versions = {}
        for day in sorted(root.glob("*")):
            if not is_date_directory(day) or day.is_symlink():
                continue
            try:
                # Workspace containment also rejects Windows directory junctions.
                files.checked(day)
            except ValueError:
                continue

            for path in sorted(day.glob(f"{source.name}_*.md")):
                if path.is_symlink():
                    continue
                relative = path.relative_to(files.workspace).as_posix()
                try:
                    if not source.owns_record(relative):
                        continue
                    info = files.checked(path).stat(follow_symlinks=False)
                except (FileNotFoundError, NotADirectoryError, ValueError):
                    continue
                if S_ISREG(info.st_mode):
                    versions[relative] = info.st_mtime_ns
        return versions

    async def execute(self):
        files = WorkspaceFiles(self.workspace_path)
        snapshots = files.path(f"{self.config_value('metadata_dir')}/memory_dream")
        self.require_paths(snapshots, files.path(self.config_value("reme_agent_dir")))
        control = await read_connector_control(self, self.connector_job)
        targets = control.get("runtime_names", self.runtime_names)
        if not control["enabled"] or not targets:
            self.context.response.answer = {"queued": 0, "skipped": "paused or no recipients"}
            return self.context.response
        source_runtime = await self.agent_manager.resolve(self.source_runtime)
        if "proactive-record" not in source_runtime.binding.skills:
            raise ValueError("Daily memory source must produce proactive-record daily files")
        source = SourceRef(
            source_id=f"preset:{self.connector_job}",
            name=control.get("name", "Daily memory"),
            trigger_type="event",
        )
        queued = scanned = 0
        errors = {}
        for name in targets:
            try:
                if name == self.source_runtime or (await self.agent_manager.definition(name)).agent_type != "event":
                    raise ValueError("Daily memory recipients must be separate event-triggered tasks")
                snapshot_path = files.checked(snapshots / f"{name}.json")
                async with await get_path_lock(snapshot_path):
                    # A failed source round removes its draft before releasing this lease.
                    async with source_runtime.execution():
                        current = await asyncio.to_thread(self.scan, files, source_runtime)
                    scanned = len(current)
                    queued += await self.deliver(files, snapshot_path, current, name, source)
            except (OSError, ValueError, RuntimeError) as exc:
                errors[name] = str(exc) or type(exc).__name__
        if errors:
            raise RuntimeError(f"Daily memory delivery failed: {errors}")
        self.context.response.answer = {
            "scanned": scanned,
            "queued": queued,
            "source_runtime": self.source_runtime,
            "runtime_names": targets,
        }
        return self.context.response

    async def deliver(self, files, snapshot_path, current, name, source):
        """Advance only this recipient's checkpoint after durable queue admission."""
        previous = await asyncio.to_thread(files.read_json, snapshot_path, {})
        if not isinstance(previous, dict) or any(
            not isinstance(path, str) or type(version) is not int for path, version in previous.items()
        ):
            raise ValueError("Invalid daily memory snapshot")
        changed = [path for path, version in current.items() if previous.get(path) != version]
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
            await self.agent_manager.append_events(name, events, source_ref=source)
            previous.update({path: current[path] for path in batch})
            await complete_in_thread(files.write_json, snapshot_path, previous)
        # Removed sources only leave the snapshot; user memory is never deleted here.
        await complete_in_thread(files.write_json, snapshot_path, current)
        return len(changed)
