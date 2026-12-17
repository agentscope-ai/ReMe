"""Personal reminders have independent producer and recipient permissions."""

import re
from datetime import UTC, datetime

from ...core.registry import R
from ...schema.notice import Notice
from .base import BaseInbox


@R.register("reme")
class ReMeInbox(BaseInbox):
    async def _change_notice(self, notice_id, change):
        if not re.fullmatch(r"n_[0-9a-f]{64}", notice_id or ""):
            raise ValueError("Invalid notice_id")
        return await self.update_record(notice_id, change)

    async def record_receipt(self, notice_id, kind):
        """Only the trusted channel adapter supplies these events."""
        if kind not in ("delivered", "user_read"):
            raise ValueError("Unknown receipt")
        field = kind + "_at"
        now = datetime.now(UTC).isoformat()

        def receive(row):
            if not row or row["status"] == "cancelled":
                raise PermissionError("Reminder is unavailable")
            row[field] = row[field] or now
            return row

        return await self._change_notice(notice_id, receive)

    async def manage(self, action, *, source=None, status=None, message=None, dedup_key=None, notice_id=None):
        if action == "list":
            if status is None and source is None:
                status = "pending"
            rows = [
                row
                for row in await self.records("n_")
                if (source is None or row["source"] == source) and (status is None or row["status"] == status)
            ]
            return sorted(rows, key=lambda row: (row["priority"], row["received_at"]))
        now = datetime.now(UTC).isoformat()
        if action == "add" and source:
            key = self.key("n_", source, dedup_key)
            fields = Notice.model_validate(message).model_dump(mode="json")

            def add(row):
                created = not row
                if created:
                    row.update(
                        notice_id=key,
                        source=source,
                        dedup_key=dedup_key,
                        received_at=now,
                        status="pending",
                        agent_read_at=None,
                        delivered_at=None,
                        user_read_at=None,
                        **fields,
                    )
                return row, created

            result, created = await self.update_record(key, add)
            if created:
                self.wake()
            return result

        def change(row):
            if not row or source and source != row["source"]:
                raise PermissionError("Unknown reminder")
            if (
                action == "cancel"
                and source
                and not any(row[key] for key in ("agent_read_at", "delivered_at", "user_read_at"))
            ):
                row["status"] = "cancelled"
            elif action == "mark_read" and source is None and row["status"] != "cancelled":
                row.update(status="read", agent_read_at=row["agent_read_at"] or now)
            else:
                raise PermissionError("Reminder action is unavailable")
            return row

        return await self._change_notice(notice_id, change)
