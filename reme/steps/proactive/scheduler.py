"""Background Job that schedules the Manager's Proactive Runtimes."""

import asyncio
from datetime import timezone
from hashlib import sha256

from .base import BaseAgentStep
from ...schema.proactive_agent import TIME_EVENT_SOURCE
from ...core.registry import R
from ...schema import Event


@R.register("agent_manager_loop_step")
class AgentManagerLoopStep(BaseAgentStep):
    """Own scheduler workers; Components retain resources and per-task state."""

    async def _work(self, runtime):
        try:
            response = await self.run_job("run_proactive_agent", agent_name=runtime.name)
            if not response.success:
                raise RuntimeError(str(response.answer))
            runtime.completed_round()
        except Exception as exc:
            runtime.failed_round(exc)
            self.logger.error(f"Task {runtime.name} failed: {exc}")
        finally:
            runtime.worker = None
            runtime.live_turns.notify()

    async def tick_runtime(self, runtime, definition):
        """Recover handoffs, admit due schedule input and start one eligible worker."""
        await runtime.recover_handoffs()
        if definition.agent_type in ("interval", "time"):
            # A pause or schedule edit can land after discovery. Admit the
            # trigger under the same lock as manager updates.
            async with runtime.schedule_lock:
                definition = await runtime.definition(include_deleted=True)
                await self._schedule(runtime, definition)
        else:
            await self._schedule(runtime, definition)

    async def _schedule(self, runtime, definition):
        if not definition.enabled or runtime.closed or runtime.retiring:
            runtime.next_trigger(definition)
            return
        now = runtime.now()
        scheduled = None
        receipt = None
        if definition.agent_type == "interval":
            if runtime.worker is None and not runtime.execution_lock.locked():
                snapshot = await runtime.inbox.snapshot()
                receipt = snapshot["receipt"]
                scheduled = runtime.interval_trigger(definition, snapshot)
        elif definition.agent_type == "time":
            scheduled = runtime.scheduled(definition, now)
        if scheduled is not None and scheduled.timestamp() <= now.timestamp():
            if definition.agent_type == "interval":
                predecessor = receipt.metadata["run_id"] if receipt else ""
                key = f"{runtime.name}\0{scheduled.astimezone(timezone.utc).isoformat()}\0{predecessor}"
                event_id = f"interval-{sha256(key.encode()).hexdigest()}"
            else:
                event_id = f"time-{runtime.name}-{int(scheduled.timestamp())}"
            try:
                await runtime.inbox.append(
                    Event(
                        id=event_id,
                        event_ts=scheduled,
                        source=TIME_EVENT_SOURCE,
                        description=f"Scheduled trigger: {scheduled.isoformat()}",
                    ),
                    wait=False,
                )
            except TimeoutError:
                pass
            else:
                if definition.agent_type == "time":
                    runtime.advance_schedule(definition, now)
        reason, _ = runtime.waiting_state(definition, await runtime.inbox.snapshot())
        if reason or runtime.worker is not None or runtime.execution_lock.locked():
            return
        runtime.worker = asyncio.create_task(self._work(runtime), name=f"agent:{runtime.name}")

    async def tick(self):
        """Run one scheduling pass without storing state on the Step."""
        manager = self.agent_manager
        definitions, runtimes, _ = await manager.discover()
        for name, runtime in runtimes.items():
            try:
                await self.tick_runtime(runtime, definitions[name])
            except (OSError, ValueError, RuntimeError) as exc:
                self.logger.error(f"Task {name}: {exc}")

    async def execute(self):
        stop = self.context.stop_event
        if not isinstance(stop, asyncio.Event):
            raise RuntimeError("Agent scheduling requires a BackgroundJob stop_event")
        try:
            while not stop.is_set() and not self.agent_manager.closed:
                await self.tick()
                try:
                    await asyncio.wait_for(stop.wait(), timeout=1)
                except TimeoutError:
                    pass
        finally:
            workers = [runtime.worker for runtime in self.agent_manager.runtimes.values() if runtime.worker]
            for worker in workers:
                worker.cancel()
            await asyncio.gather(*workers, return_exceptions=True)
        return self.context.response
