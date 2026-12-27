import asyncio
import json
import signal

import psutil

from ..schema.job import FlowError, now, uid
from .channel import encode
from .pages import collect_page, log_page
from .process import identity, signal_group
from .task_process import spawn


class TaskManager:
    def __init__(self, server):
        self.server = server
        self.store = server.store.tasks
        self.catalog = server.catalog
        self.cfg = server.config.daemon
        self.live: dict[str, tuple[int, float]] = {}
        self.runners = {}
        self.unverified = set()
        self.logs = server.paths.logs / "tasks"
        self.logs.mkdir(exist_ok=True, parents=True, mode=0o700)

    def recover(self):
        for row in self.store.rows(pending=True):
            try:
                alive = row.get("pid") and psutil.Process(row["pid"]).create_time() == row.get("created")
            except psutil.NoSuchProcess:
                alive = False
            except psutil.AccessDenied:
                alive = True
            # A child cannot run until we have persisted its identity and sent the handshake.
            self.store.save(row, state="unknown" if alive else "lost")
            if alive:
                self.unverified.add(row["task_id"])

    def recheck(self):
        for tid in self.unverified.copy():
            row = self.store.get(tid)
            try:
                if psutil.Process(row["pid"]).create_time() == row["created"]:
                    continue
            except psutil.AccessDenied:
                continue
            except psutil.NoSuchProcess:
                pass
            self.store.save(row, state="lost")
            self.unverified.remove(tid)

    def summary(self):
        counts = self.store.counts(pending=True)
        return {
            "running": counts.get("running", 0),
            "states": counts,
        }

    def submit(self, caller, name, args, origin):
        args = self.catalog.validate(name, args)
        owner = origin.get("schedule_name") or caller.subject
        existing = self.store.pending(owner, name, args)
        if existing:
            return existing["task_id"]
        if self.server.stopping or self.server.service.blocked:
            raise FlowError("draining")
        tid = uid()
        record = dict(
            task_id=tid,
            state="starting",
            name=name,
            owner=owner,
            origin=origin,
            progress=None,
            submitted_at=now(),
            result=None,
            error=None,
            version=self.server.application.version,
            snapshot=self.server.plan.snapshot(name),
        )
        self.store.insert(record, args, self.catalog.get(name).reconcile)
        self.server.notify("task.submitted", record)
        self.runners[tid] = asyncio.create_task(self.launch(tid))
        return tid

    async def close(self):
        for tid in list(self.runners):
            self.stop(self.store.get(tid), self.cfg.drain_timeout)
        await asyncio.gather(*self.runners.values(), return_exceptions=True)

    async def capture_log(self, stream, path):
        limit = self.server.config.logging.max_file_mb * 1024**2
        try:
            with path.open("ab") as log:
                while block := await stream.read(16384):
                    if log.tell() + len(block) > limit:
                        log.seek(0)
                        log.truncate()
                        path.with_suffix(".log.truncated").touch()
                    log.write(block)
                    log.flush()
        except OSError as exc:
            # Keep draining the pipe so a failed log write cannot block task completion.
            self.server.logger.warning("task log unavailable: %s", type(exc).__name__)
            while await stream.read(16384):
                pass

    async def launch(self, tid):
        row = self.store.get(tid)
        proc = None
        log_reader = None
        result = None
        state = "failed"
        error = "launch_failed"
        try:
            if row["snapshot"] != self.server.plan.snapshot(row["name"]):
                raise FlowError("version_unavailable")
            if row["state"] == "stopping":
                state = "cancelled"
                return
            spec = dict(
                **self.server.bootstrap,
                id=tid,
                task=row["name"],
                snapshot=row["snapshot"],
                args=self.store.params(tid),
                schedule_name=row["origin"].get("schedule_name"),
            )
            raw = encode(spec)
            config = self.server.config
            proc = await spawn(config, self.catalog.get(row["name"]), self.server.child_env, asyncio.subprocess.PIPE)
            assert proc.stdin is not None
            assert proc.stdout is not None
            assert proc.stderr is not None
            pid, born = identity(proc)
            self.live[tid] = (pid, born)
            log_reader = asyncio.create_task(self.capture_log(proc.stderr, self.logs / (tid + ".log")))
            row = self.store.save(self.store.get(tid), pid=pid, created=born)
            if row["state"] == "stopping":
                state = "cancelled"
                return
            received = False
            async with asyncio.timeout(self.cfg.startup_timeout):
                proc.stdin.write(raw)
                await proc.stdin.drain()
                first = await proc.stdout.readline()
                if not first:
                    raise FlowError("launch_failed")
                hello = json.loads(first)
                if hello["kind"] != "ready":
                    raise FlowError(hello.get("code", "launch_failed"))
                row = self.store.get(tid)
                if row["state"] == "stopping":
                    state = "cancelled"
                    return
                self.store.save(row, state="running", started_at=now())
                self.server.notify("task.started", row)
                proc.stdin.write(b"go\n")
                await proc.stdin.drain()
            async for line in proc.stdout:
                msg = json.loads(line)
                kind = msg["kind"]
                if kind == "progress":
                    self.store.save(self.store.get(tid), progress=msg["value"])
                elif kind == "result":
                    received = True
                    result = msg["value"]
                elif kind == "error":
                    error = msg["code"]
                elif kind == "cancelled":
                    state = "cancelled"
            code = await proc.wait()
            if code == 0 and received:
                state = "succeeded"
            elif code <= 0 and self.store.get(tid)["state"] == "stopping":
                state = "cancelled"
        except Exception as exc:
            if self.store.get(tid)["state"] == "stopping":
                state = "cancelled"
            elif isinstance(exc, TimeoutError):
                error = "startup_timeout"
            else:
                error = exc.code if isinstance(exc, FlowError) else type(exc).__name__
        finally:
            if proc and proc.returncode is None:
                if tid in self.live:
                    signal_group(*self.live[tid], signal.SIGKILL)
                else:
                    proc.kill()
                await proc.wait()
            if log_reader:
                await asyncio.gather(log_reader, return_exceptions=True)
            row = self.store.save(
                self.store.get(tid),
                state=state,
                error=error if state == "failed" else None,
                result=result if state == "succeeded" else None,
                exit_code=proc.returncode if proc else None,
            )
            self.server.notify("task." + state, row)
            self.runners.pop(tid, None)
            self.live.pop(tid, None)

    def stop(self, row, grace):
        tid = row["task_id"]
        if row["state"] in ("starting", "running"):
            self.store.save(row, state="stopping")
            if tid in self.live:
                signal_group(*self.live[tid], signal.SIGTERM)
                asyncio.get_running_loop().call_later(grace, self.force, tid)
        return self.public(row)

    def force(self, tid):
        if tid in self.live:
            signal_group(*self.live[tid], signal.SIGKILL)

    def public(self, row):
        data = {k: v for k, v in row.items() if k not in {"owner", "snapshot", "created"}}
        data["resources"] = self.server.sampler.by_task.get(row["task_id"])
        return data

    def delete(self, tid):
        self.store.delete(tid)
        for suffix in (".log", ".log.truncated"):
            (self.logs / (tid + suffix)).unlink(missing_ok=True)

    def prune(self):
        for tid in self.store.candidates(self.cfg.retention_days, 500, policy=self.cfg):
            self.delete(tid)
        self.store.compact()

    def manage(self, req, caller):
        op = req.action
        name = getattr(req, "name", None)
        if op == "types":
            return [self.catalog.describe(n) for n in self.catalog.types if not name or n == name]
        if op == "stats":
            counts = self.store.counts(name=name)
            return {"states": counts, "total": sum(counts.values()), "sampled_at": now()}
        if op == "list":
            rows = ((f"task-{seq}", self.public(row)) for seq, row in self.store.page(req, None, None))
            return collect_page(rows, req.limit)
        if op == "cleanup":
            ids = self.store.candidates(req.retention_days, req.limit, name=name)
            if not req.dry_run:
                for tid in ids:
                    self.delete(tid)
            return {"candidates": ids, "deleted": [] if req.dry_run else ids, "dry_run": req.dry_run}
        row = self.store.get(req.task_id)
        if op == "get":
            return self.public(row)
        if op == "logs":
            return log_page(self.logs / (req.task_id + ".log"), req)
        if op == "stop":
            return self.stop(row, req.grace_seconds)
        if op == "delete":
            self.delete(req.task_id)
            return {"deleted": req.task_id}
        raise FlowError("unsupported_action")
