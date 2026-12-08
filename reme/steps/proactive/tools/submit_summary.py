"""Submit one concise reminder, defaulting to P2."""

import asyncio

from ..base import BaseAgentStep
from ....core.registry import R
from ....schema.proactive_runtime import SubmitSummaryRequest
from ....schema.agent_inbox import NotificationRef
from ....schema.proactive_trace import InputTrace


@R.register("submit_summary_step")
class SubmitSummaryStep(BaseAgentStep):
    """A stale turn or a service caller cannot submit another round's summary."""

    async def execute(self):
        request = SubmitSummaryRequest.model_validate(self.parameters())
        runtime = await self.agent_manager.resolve(self.context.get("_agent_name"))
        run = runtime.active_run
        if (
            run is None
            or self.context.get("_run_id") != run["run_id"]
            or "submit_summary" not in runtime.binding.job_tools
        ):
            raise ValueError("Summary submission requires the active background round")
        self.require_paths(runtime.directory)
        if not request.messages:
            self.context.response.answer = {"submitted": False}
            return self.context.response
        if runtime.markdown_run is not None:
            await asyncio.to_thread(runtime.markdown_run.require_valid)
        trace = InputTrace.model_validate(run, extra="ignore")
        notification = NotificationRef(
            id=NotificationRef.message_identity(runtime.name, trace.run_id),
            source_agent=runtime.name,
            message=request.messages,
            priority=request.priority,
            paths=runtime.markdown_run.last_report["changed_paths"] if runtime.markdown_run is not None else [],
            created_at=runtime.now(),
            trace=trace,
        )
        delivery = await runtime.outbox.prepare_reference(notification)
        run["notification_requested"] = True
        self.context.response.answer = {
            "submitted": True,
            "notification_id": notification.id,
            "delivery_id": delivery.id,
        }
        return self.context.response
