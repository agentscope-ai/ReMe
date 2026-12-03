"""Read the paper Runtime's published daily notes for the live dashboard."""

import asyncio

from pydantic import BaseModel, ConfigDict, Field

from reme.schema.proactive_agent import ProactiveRecordDecision
from reme.steps.proactive.base import BaseAgentStep
from reme.utils.proactive_record import split_record


class RecordsPage(BaseModel):
    """A commit cursor remains stable when newer rounds finish."""

    model_config = ConfigDict(extra="forbid", strict=True)
    before: str | None = Field(default=None, max_length=120)
    limit: int = Field(default=8, ge=1, le=20)


class ListPaperRecordsStep(BaseAgentStep):
    """Only receipts from the fixed paper task can select a workspace file."""

    def read_page(self, runtime, receipts, page):
        """Return the latest bounded page, including moved or unavailable notes."""
        entries = []
        ordered = sorted(receipts, key=lambda item: (item.consume_ts, item.metadata.get("run_id", "")), reverse=True)
        for receipt in ordered:
            for relative in receipt.metadata.get("record_paths", []):
                timestamp = receipt.consume_ts.isoformat(timespec="microseconds")
                cursor = f"{timestamp}_{receipt.metadata.get('run_id', '')}"
                if page.before is not None and cursor >= page.before:
                    continue
                if len(entries) == page.limit:
                    return {"records": entries, "next_cursor": entries[-1]["id"]}
                entry = {"id": cursor, "committed_at": timestamp}
                try:
                    if not runtime.owns_record(relative):
                        continue
                    path = runtime.files.path(relative)
                    self.require_paths(path)
                    metadata, body = split_record(runtime.files.read(path))
                    decision = ProactiveRecordDecision.parse(metadata)
                    body = body.strip()
                    entry.update(
                        markdown=body[:32000],
                        truncated=len(body) > 32000,
                        message=decision.reminder_message,
                        priority=decision.reminder_priority,
                    )
                except (FileNotFoundError, ValueError):
                    entry["unavailable"] = True
                entries.append(entry)
        return {"records": entries, "next_cursor": None}

    async def execute(self):
        """Resolve the task locally before reading its bounded set of committed records."""
        page = RecordsPage.model_validate(self.parameters())
        runtime = await self.agent_manager.resolve("paper")
        self.require_paths(runtime.directory, runtime.daily_directory)
        receipts = await runtime.inbox.receipts()
        self.context.response.answer = await asyncio.to_thread(self.read_page, runtime, receipts, page)
        return self.context.response
