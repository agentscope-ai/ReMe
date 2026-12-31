import asyncio
import logging
import signal
import sys
import time

import psutil

from ..schema.common import FlowError, uid
from ..schema.management import page
from .pages import log_page
from .process import identity, signal_group


class ServiceManager:
    def __init__(self, server):
        self.server = server
        self.store = server.store
        self.worker = None
        self.wid = None
        self.process = None
        self.state = "starting"
        self.pulse = {}
        self.last_seen = 0
        self.restart = None
        self.pending = None
        self.started = time.monotonic()
        self.restarts = 0
        self.drained = self.store.get("maintenance", False)
        self.readers = set()

    @property
    def blocked(self):
        return self.drained or self.state != "running"

    def status(self, restart_id=None):
        stale = time.monotonic() - self.last_seen > 5
        server = self.server
        data = {
            "app_name": server.application.app_name,
            "instance": server.paths.instance,
            "url": server.config.service.client_url,
            "version": server.application.version,
            "state": self.state,
            "ready": not stale and not self.blocked,
            "worker_id": self.wid,
            "pid": self.worker[0] if self.worker else None,
            "restart_count": self.restarts,
            "uptime_seconds": int(time.monotonic() - self.started),
            "drained": self.drained,
            "jobs": dict(**self.pulse, stale=stale),
            "tasks": server.tasks.summary(),
            "resources": server.sampler.snapshot,
        }
        if restart_id:
            data["restart"] = self.restart_status(restart_id)
        return data

    def restart_status(self, restart_id):
        if self.restart and self.restart["restart_id"] == restart_id:
            return self.restart.copy()
        for event in self.store.history():
            if event.get("restart_id") == restart_id and "state" in event:
                return {k: event[k] for k in ("restart_id", "worker_id", "state")}
        raise FlowError("not_found")

    def manage(self, req, *, local=False):
        op = req.action
        if op == "status":
            return self.status(req.restart_id)
        if op == "get_launch":
            return self.server.describe()
        if op == "history":
            return page(self.store.history(), req)
        if op == "diagnose":
            return dict(
                self.status(),
                heartbeat_age=round(time.monotonic() - self.last_seen, 2) if self.last_seen else None,
                recent=self.store.history()[:5],
            )
        if op == "logs":
            return log_page(self.server.paths.logs / "app.log", req, req.source)
        if req.expected_worker_id and req.expected_worker_id != self.wid:
            raise FlowError("stale_worker")
        if op == "restart":
            if self.restart is not None:
                raise FlowError("restart_in_progress")
            self.pending = self.server.preflight(req.env, req.cli_args)
            self.restart = {"state": "reserved", "restart_id": uid(), "worker_id": uid()}
            asyncio.get_running_loop().call_later(10, self.expire, self.restart["restart_id"])
            if local:
                self.confirm(self.restart["restart_id"])
            return self.restart.copy()

        drained = op == "drain"
        if self.drained != drained:
            self.store.save("maintenance", drained)
            self.drained = drained
        return {"worker_id": self.wid, "drained": drained, "state": "draining" if drained else "resuming"}

    def finish_restart(self, state):
        assert self.restart is not None
        self.restart["state"] = state
        self.store.event("restart", **self.restart)
        self.restart = None
        self.pending = None

    def expire(self, rid):
        if self.restart and self.restart["restart_id"] == rid and self.restart["state"] == "reserved":
            self.finish_restart("expired")

    def confirm(self, rid):
        if self.restart and self.restart["restart_id"] == rid and self.restart["state"] == "reserved":
            self.restart["state"] = "restarting"
            self.state = "restarting"

    def heartbeat(self, msg):
        self.pulse = msg["summary"]
        self.last_seen = time.monotonic()
        if self.state == "starting":
            if self.pending and (not self.restart or self.restart["worker_id"] == self.wid):
                # Commit both groups together only after the new worker signals readiness.
                self.server.activate(self.pending)
                self.pending = None
            self.state = "running"
            self.store.event("started", self.wid)
            self.server.logger.info("daemon ready worker=%s", self.wid)
            if self.restart and self.restart["worker_id"] == self.wid:
                self.finish_restart("ready")
        return {"drained": self.blocked, "events": self.server.take_events()}

    async def log_output(self, stream):
        levels = logging.getLevelNamesMapping()

        def emit(raw):
            text = raw.decode(errors="replace").rstrip("\r")
            level = levels.get(text.partition(":")[0], logging.INFO)
            self.server.logger.log(level, "worker %s", text)

        pending = b""
        while data := await stream.read(8192):
            *lines, pending = (pending + data).split(b"\n")
            for line in lines:
                emit(line)
            if len(pending) >= 65536:
                emit(pending)
                pending = b""
        if pending:
            emit(pending)

    async def start(self):
        self.state = "starting"
        self.last_seen = 0
        self.pulse = {}
        self.wid = self.restart["worker_id"] if self.restart else uid()
        endpoint = self.server.channel.new_worker()
        launch = self.pending or self.server.current
        payload = launch.worker_packet(self.wid, endpoint)
        timeout = launch.config.daemon.startup_timeout
        self.deadline = time.monotonic() + timeout
        try:
            async with asyncio.timeout(timeout):
                await self.spawn(payload, launch.env)
        except (OSError, psutil.NoSuchProcess) as exc:
            # Enter the same recovery path as a worker that exited before its first heartbeat.
            self.server.logger.error("Worker launch failed: %s", type(exc).__name__)
            self.deadline = 0

    async def spawn(self, payload, env):
        p = self.process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            f"{(__package__ or '').rpartition('.')[0]}.daemon.worker",
            env=env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            start_new_session=True,
            limit=1024 * 1024,
        )
        assert p.stdin is not None
        assert p.stdout is not None
        self.worker = identity(p)
        drain = asyncio.create_task(self.log_output(p.stdout))
        self.readers.add(drain)
        drain.add_done_callback(self.readers.discard)
        p.stdin.write(payload)
        await p.stdin.drain()
        p.stdin.close()

    async def stop(self):
        if self.worker and self.process and self.process.returncode is None:
            signal_group(*self.worker, signal.SIGTERM)
            try:
                await asyncio.wait_for(self.process.wait(), self.server.config.daemon.drain_timeout)
            except TimeoutError:
                self.server.logger.error("Worker %s exceeded drain deadline, cleanup unconfirmed", self.wid)
                signal_group(*self.worker, signal.SIGKILL)
                await self.process.wait()
        self.worker = self.process = None
        self.server.channel.worker = None

    async def monitor(self):
        failures = 0
        await self.start()
        while not self.server.stopping:
            await asyncio.sleep(0.1)
            if self.server.stopping:
                break
            if self.state == "restarting" and self.restart:
                await self.stop()
                self.restarts += 1
                await self.start()
            elif (self.process and self.process.returncode is not None) or (
                self.state == "starting" and time.monotonic() > self.deadline
            ):
                self.store.event("crashed", self.wid, exit_code=self.process.returncode if self.process else None)
                if self.restart:
                    self.finish_restart("failed")
                await self.stop()
                self.state = "failed"
                failures += 1
                if failures <= 3:
                    await asyncio.sleep(0.25 * 2**failures)
                    if not self.server.stopping and not self.restart:
                        self.restarts += 1
                        try:
                            # Recovery reuses the last successful inputs and rereads the YAML.
                            self.pending = self.server.preflight()
                        except FlowError as exc:
                            self.server.logger.error("Worker preflight failed: %s", exc)
                            continue
                        await self.start()
            elif self.state == "running" and time.monotonic() > self.deadline:
                failures = 0
