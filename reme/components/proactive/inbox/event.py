"""Observed events for one background Runtime."""

from datetime import datetime
from copy import deepcopy

from .base import BaseInbox
from ....core.registry import R
from ....schema.event import Event
from ....schema import ApplicationConfig
from ....utils.files.path_lock import get_path_lock
from ....utils.files.workspace_files import WorkspaceFiles


@R.register("event")
class EventInbox(BaseInbox):
    """Validate the observation contract and order inputs by observation time."""

    overview_kind = "event"

    async def append(self, items, *, wait=False, source_ref=None):
        """Finish resource-reference admission before a retention scan can start."""
        config = self.app_context.app_config if self.app_context else ApplicationConfig()
        root = WorkspaceFiles(self.workspace_path).path(config.resource_dir)
        async with await get_path_lock(root):
            return await super().append(items, wait=wait, source_ref=source_ref)

    def validate_item(self, value):
        """Validate and normalize one durable queue payload."""
        if hasattr(value, "model_dump"):
            value = value.model_dump(mode="json")
        return Event.model_validate(value).model_dump(mode="json")

    @staticmethod
    def sort_key(item):
        """Keep producer order unless a typed Inbox supplies an ordering."""
        return datetime.fromisoformat(item["event_ts"]), item["id"]

    async def snapshot(self):
        """Expose admission time and unique pending QA turns without reading resources."""
        async with self.changed:
            self._check_open()
            completed = {turn for items, _ in self._history for item in items for turn in item["completed_turn_ids"]}
            pending = {turn for item in self._pending.values() for turn in item["completed_turn_ids"]}
            received = [self._received_at[key] for key in self._pending if self._received_at.get(key)]
            return deepcopy(
                {
                    **self._snapshot(),
                    "pending_turns": len(pending - completed),
                    "pending_ids": list(self._pending),
                    "oldest_received_at": min(received) if received else None,
                },
            )

    async def session_for_run(self, run_id=None):
        """Resolve only successful runs from this task's durable receipts."""
        async with self.changed:
            self._check_open()
            for _, receipt in reversed(self._history):
                record = receipt.metadata
                if record.get("run_id") and record.get("session_id") and run_id in (None, record["run_id"]):
                    return record["run_id"], record["session_id"]
            if run_id is not None:
                raise ValueError(f"No completed task run for {run_id}")
            return None

    async def pending_events(self):
        """Freeze routing from a consistent input snapshot without claiming files."""
        async with self.changed:
            self._check_open()
            return deepcopy(sorted(self._pending.values(), key=self.sort_key))
