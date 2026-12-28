from dataclasses import asdict

from ...core.access.policy import current_execution
from ..base import BaseComponent


class BaseDaemonClient(BaseComponent):
    """Keep the worker protocol independent of how the daemon is reached."""

    component_type = "daemon_client"

    async def _send(self, op, **data):
        raise NotImplementedError

    async def heartbeat(self, *, registered: int, running: int):
        return await self._send("heartbeat", summary={"registered": registered, "running": running})

    async def confirm_restart(self, restart_id: str):
        return await self._send("confirm", restart_id=restart_id)

    async def schedules(self):
        return await self._send("schedules")

    async def set_schedule_paused(self, name: str, *, paused: bool):
        return await self._send("schedule", name=name, paused=paused)

    async def active_tasks(self):
        return await self._send("active")

    async def manage_service(self, request, *, caller):
        return await self._send("service", request=request.model_dump(), caller=asdict(caller))

    async def manage_task(self, request, *, caller):
        return await self._send("task", request=request.model_dump(), caller=asdict(caller))

    async def acknowledge(self, task_id: str, *, caller) -> bool:
        """Allow retention cleanup after the application commits a terminal task's outcome."""
        return await self._send("ack", task_id=task_id, caller=asdict(caller))

    async def submit(self, name, args, *, caller):
        execution = current_execution.get() or {}
        source = {
            k: execution[k]
            for k in ("job", "worker_id", "execution_id", "request_id", "schedule_name")
            if k in execution
        }
        result = await self._send(
            "submit",
            name=name,
            args=args,
            caller=asdict(caller),
            origin=source,
        )
        if execution:
            execution["task_ids"].append(result)
        return result
