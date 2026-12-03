"""Observed events for one background Runtime."""

from datetime import datetime

from .base import BaseInbox
from ....core.registry import R
from ....schema.event import Event


@R.register("event")
class EventInbox(BaseInbox):
    """Validate the observation contract and order inputs by observation time."""

    overview_kind = "event"

    def validate_item(self, value):
        """Validate and normalize one durable queue payload."""
        if hasattr(value, "model_dump"):
            value = value.model_dump(mode="json")
        return Event.model_validate(value).model_dump(mode="json")

    @staticmethod
    def sort_key(item):
        """Keep producer order unless a typed Inbox supplies an ordering."""
        return datetime.fromisoformat(item["event_ts"]), item["id"]

    async def session_for_run(self, run_id):
        """Resolve only successful runs from this task's durable receipts."""
        async with self.changed:
            self._check_open()
            for _, receipt in reversed(self._history):
                record = receipt.metadata
                if record.get("run_id") and record.get("session_id") and run_id in (None, record["run_id"]):
                    return record["run_id"], record["session_id"]
            if run_id is None:
                raise ValueError("No completed task run yet")
            raise ValueError(f"No completed task run for {run_id}")
