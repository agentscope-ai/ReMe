from dataclasses import asdict

from ..core.access.policy import current_execution
from ..core.registry import register
from ..schema import FlowError
from .base import BaseComponent

__all__ = ["DaemonClient"]


@register("local")
class DaemonClient(BaseComponent):
    component_type = "daemon_client"

    def __init__(self, endpoint=None, **kwargs):
        super().__init__(**kwargs)
        self.endpoint = endpoint

    async def _start(self):
        if not self.endpoint:
            raise FlowError("daemon_unavailable")

    async def internal(self, op, **data):
        from ..daemon.channel import send

        return await send(self.endpoint, op, **data)

    async def manage_service(self, request, *, caller):
        return await self.internal("service", request=request.model_dump(), caller=asdict(caller))

    async def manage_task(self, request, *, caller):
        return await self.internal("task", request=request.model_dump(), caller=asdict(caller))

    async def acknowledge(self, task_id: str, *, caller) -> bool:
        """Allow retention cleanup after the application commits a terminal task's outcome."""
        return await self.internal("ack", task_id=task_id, caller=asdict(caller))

    async def submit(self, name, args, *, caller):
        execution = current_execution.get() or {}
        source = {
            k: execution[k]
            for k in ("job", "worker_id", "execution_id", "request_id", "schedule_name")
            if k in execution
        }
        result = await self.internal(
            "submit",
            name=name,
            args=args,
            caller=asdict(caller),
            origin=source,
        )
        if execution:
            execution["task_ids"].append(result)
        return result
