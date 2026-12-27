import asyncio
from copy import deepcopy
from time import monotonic

from ..core.access.policy import MANAGEMENT, current_caller, current_execution, visible
from ..core.context import RuntimeContext
from ..jobs import BaseJob
from ..schema import FlowError, Response
from .history import JobHistory


class JobManager:
    def __init__(self, app):
        self.app = app
        self.jobs = {name: BaseJob(app, name, cfg) for name, cfg in app.config.jobs.items()}
        self.history = JobHistory(app.config.job_history_limit)
        self.handles = {}
        self.aliases = app.registry.aliases.get("jobs", {})
        self._background = set()

    def background(self, coroutine):
        task = asyncio.create_task(coroutine)
        self._background.add(task)
        task.add_done_callback(self._background.discard)
        return task

    def full_name(self, name):
        return self.jobs[name].full_name if name in self.jobs else name

    def public(self, caller):
        return {n: j for n, j in self.jobs.items() if visible(self.app, caller, j)}

    def get_visible(self, name, caller):
        # Resolve names first so hiding a job cannot redirect a short name.
        name = self.aliases.get(name, name)
        if name not in self.jobs and "." not in name:
            candidates = [key for key in self.jobs if key.endswith("." + name)]
            if len(candidates) > 1:
                raise FlowError("ambiguous_job", f"Ambiguous Job {name}, use a full name")
        job = self.jobs.get(name)
        return job if job and visible(self.app, caller, job) else None

    async def call(self, name, params, caller):
        job = self.get_visible(name, caller)
        if not job:
            return Response().fail(FlowError("not_found"))
        return await self.call_visible(job, params, caller)

    async def call_visible(self, job, params, caller):
        """Run an already authorized job in its own cancellable task."""
        return await asyncio.create_task(self.execute(job, params, caller))

    async def execute(self, job, params, caller, phase="call", queue=None, due=None, prepared=None, schedule_name=None):
        if not self.app.started:
            return Response().fail(FlowError("not_started"))
        started = monotonic()
        record = self.history.start(job.name, phase, self.app.worker_id, current_execution.get())
        if schedule_name:
            record["schedule_name"] = schedule_name
        if due:
            record["scheduled_at"] = due
        origin = {k: record[k] for k in ("job", "worker_id", "execution_id", "request_id", "phase")}
        eid = record["execution_id"]
        response = Response(metadata=origin.copy())
        scope = current_caller.set(caller)
        trace = current_execution.set(record)
        self.app.events.publish("job.started", origin)
        state = "failed"
        try:
            if self.app.schedules.drained and job.full_name not in MANAGEMENT | {
                "builtin.health_check",
                "builtin.version",
                "builtin.help",
            }:
                raise FlowError("draining")
            req, action = prepared if prepared is not None else job.prepare_call(params, caller)
            if job.requires_daemon and self.app.daemon is None:
                raise FlowError("daemon_unavailable")
            if action is not None:
                response.metadata["action"] = action
            ctx = RuntimeContext(self.app, req, response.metadata, record, queue=queue)
            self.handles[eid] = (asyncio.current_task(), ctx)
            if job.config.lock_group:
                lock = self.app.schedules.groups[job.config.lock_group]
                if lock.locked() and schedule_name is None:
                    raise FlowError("busy")
                async with lock:
                    response.answer = await job.run(ctx)
            else:
                response.answer = await job.run(ctx)
            try:
                response.model_dump(mode="json")
            except (ValueError, TypeError):
                response.metadata = origin.copy()
                raise FlowError("invalid_result", "Job returned a non-serializable value") from None
            if response.success:
                state = "succeeded"
            elif "error" not in response.metadata:
                response.fail(FlowError("failed"))
            if record["task_ids"]:
                response.metadata["task_ids"] = record["task_ids"].copy()
        except asyncio.CancelledError:
            state = "cancelled"
            # A management request cancels only this run. Shutdown and caller cancellation propagate.
            handle = self.handles.get(eid)
            if not self.app.started or not handle or not handle[1].cancelled.is_set():
                raise
            # A simultaneous restart also cancels the supervisor awaiting this run.
            if handle[0].uncancel():
                raise
            response.metadata["cancelled"] = True
            response.fail(FlowError("cancelled"))
        except FlowError as error:
            response.fail(error)
        except Exception as error:
            self.app.logger.error(
                "job=%s execution=%s step=%s error=%s",
                job.name,
                eid,
                record.get("step"),
                type(error).__name__,
            )
            response.fail(FlowError("internal_error"))
        finally:
            self.handles.pop(eid, None)
            self.history.finish(record, started, state)
            if schedule_name:
                response.metadata["task_ids"] = record["task_ids"]
            response.metadata.update(origin, duration_ms=record["duration_ms"])
            if not response.success:
                record["error"] = response.metadata.get("error", {}).get("code", "failed")
            self.app.events.publish("job." + state, origin, duration_ms=record["duration_ms"])
            current_caller.reset(scope)
            current_execution.reset(trace)
        return response

    async def start(self):
        await self.app.schedules.restore()
        self.app.schedules.start()

    async def close(self):
        timers = self.app.schedules.timers.values()
        tasks = {t.loop for t in timers if t.loop} | self._background
        for task, ctx in self.handles.values():
            ctx.cancelled.set()
            tasks.add(task)
        tasks.discard(asyncio.current_task())
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        for timer in timers:
            timer.loop = None

    def summary(self, j):
        states = {t.describe()["state"] for t in self.app.schedules.for_job(j.name)}
        # A disabled timer must not make a paused job look active. Jobs without timers run on demand.
        priority = ("active", "failed", "paused", "stopped", "completed", "disabled")
        state = next((value for value in priority if value in states), "active")
        return {
            "name": j.name,
            "state": state if j.config.enabled else "disabled",
            "worker_id": self.app.worker_id,
        }

    async def manage(self, req, caller):
        action = req.action
        name = getattr(req, "name", None)
        if name:
            name = self.aliases.get(name, name)
        jobs = self.jobs
        if name and name not in jobs:
            raise FlowError("not_found")
        expected = getattr(req, "expected_worker_id", None)
        if expected and expected != self.app.worker_id:
            raise FlowError("stale_worker")
        h = self.history
        if action == "stats":
            return [h.stats(n) for n in ([name] if name else jobs)]
        if action in ("list", "running", "history"):
            if action == "list":
                rows = [self.summary(j) for j in jobs.values()]
            elif action == "running":
                rows = [d for d in h.active.values() if d["job"] in jobs and (not name or name == d["job"])]
            else:
                rows = [d for d in h.finished[name] if not req.execution_id or d["execution_id"] == req.execution_id]
            if getattr(req, "state", None):
                rows = [r for r in rows if r["state"] == req.state]
            return deepcopy(page(rows, req))
        job = jobs[name]
        if action == "get":
            summary = self.summary(job)
            return dict(
                summary,
                steps=[step["backend"] for step in job.config.bindings()],
                schedules=[t.describe() for t in self.app.schedules.for_job(name)],
                last_execution=deepcopy(next(iter(h.finished[name]), None)),
            )
        if job.full_name in MANAGEMENT or not job.config.enabled:
            raise FlowError("unsupported_action")
        if action in ("pause", "resume") and self.app.schedules.for_job(name):
            await self.app.schedules.set_paused(name, action == "pause")
            return self.summary(job)
        if action == "cancel":
            item = self.handles.get(req.execution_id)
            if not item or item[1].execution["job"] != name:
                raise FlowError("not_found")
            task, ctx = item
            if ctx.execution["phase"] == "init":
                raise FlowError("unsupported_action")
            ctx.cancelled.set()
            task.cancel()
            return {"state": "cancelling", "execution_id": req.execution_id}
        if action == "restart" and self.app.schedules.for_job(name) and self.app.scheduler:
            await self.app.schedules.restart(name)
            return self.summary(job)
        raise FlowError("unsupported_action")


def page(rows, req):
    if req.cursor and not req.cursor.isdecimal():
        raise FlowError("invalid_request", "cursor")
    offset = int(req.cursor or 0)
    end = offset + req.limit
    return {"items": rows[offset:end], "next_cursor": str(end) if end < len(rows) else None}
