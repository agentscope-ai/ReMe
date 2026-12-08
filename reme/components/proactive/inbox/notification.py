"""Reminder references and their receiver-owned processing facts."""

from hashlib import sha256
from copy import deepcopy
import json

from .base import BaseInbox
from ....core.registry import R
from ....schema.agent_inbox import NotificationRef
from ....schema.proactive_agent import ProactiveRecordDecision
from ....schema.proactive_runtime import AgentReminder
from ....utils.proactive_record import split_record


@R.register("notification")
class NotificationInbox(BaseInbox):
    """Keep processing receipts even after they leave the displayed history window."""

    keep_processed = True
    overview_kind = "notification"

    def validate_item(self, value):
        """Validate and normalize one durable queue payload."""
        if hasattr(value, "model_dump"):
            value = value.model_dump(mode="json")
        return NotificationRef.model_validate(value).model_dump(mode="json")

    def material(self, reference):
        """Resolve reminder content and its version together."""
        reference = NotificationRef.model_validate(reference)
        if reference.record_path is None:
            text = json.dumps(reference.model_dump(mode="json"), sort_keys=True, ensure_ascii=False)
            reminder = AgentReminder(priority=reference.priority, message=reference.message, id=reference.id)
            return reminder, sha256(text.encode()).hexdigest()
        text = self.files.read(self.files.path(reference.record_path))
        decision = ProactiveRecordDecision.parse(split_record(text)[0])
        return decision.reminder(reference.record_path), sha256(text.encode()).hexdigest()

    async def reference(self, identifier):
        """Find a reference without claiming or consuming it."""
        async with self.changed:
            self._check_open()
            if identifier in self._pending:
                return NotificationRef.model_validate(self._pending[identifier])
            for batch, _ in reversed(self._history):
                for item in batch:
                    if item["id"] == identifier:
                        return NotificationRef.model_validate(item)
        return None

    async def processed(self, identifier):
        """Return the durable receiver receipt for one notification."""
        async with self.changed:
            self._check_open()
            for _, receipt in reversed(self._history):
                if identifier in receipt.item_ids:
                    return receipt.model_copy(deep=True)
        return None

    async def entries(self):
        """Snapshot references, processing state and receipts under one queue lock."""
        async with self.changed:
            self._check_open()
            claimed = set(self._claim[1]) if self._claim else set()
            values = {
                item["id"]: (NotificationRef.model_validate(item), "processed", receipt)
                for batch, receipt in self._history
                for item in batch
            }
            values.update(
                {
                    key: (
                        NotificationRef.model_validate(item),
                        "processing" if key in claimed else "pending",
                        None,
                    )
                    for key, item in self._pending.items()
                },
            )
            return deepcopy(values)

    async def pending_references(self):
        """Read pending notification payloads without claiming inputs."""
        async with self.changed:
            self._check_open()
            return [NotificationRef.model_validate(item) for item in self._pending.values()]
