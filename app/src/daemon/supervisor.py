import asyncio
import os
import re
import signal
import time
from collections import deque

import psutil

from ..config.environment import LaunchEnvironment
from ..core import Caller
from ..daemon.logging import file_logger, prune_logs
from ..schema import FlowError, ManageServiceRequest, ManageTaskRequest
from ..schema.common import uid
from ..services.auth import service_tokens
from .channel import Channel
from .launch import Launch
from .resources import Sampler
from .service_manager import ServiceManager
from .storage import Store
from .task_manager import TaskManager


class Supervisor:
    def __init__(self, cls, config, *, environment=None, cli_args=None):
        values = (environment or LaunchEnvironment()).resolve()
        self.current = Launch.prepare(cls, config, values, cli_args=cli_args)
        self.application = cls
        self.paths = self.current.plan.paths
        self.channel = Channel(self.paths, self.dispatch)
        self.stopping = False
        self.events = deque(maxlen=256)
        self.token_keys = {self.config.service.token_env}
        self.editable_env = frozenset((*self.application.launch_env, *self.token_keys))
        self.validate_tokens(self.config, self.current.env)
        self.sampler = Sampler()

    @property
    def config(self):
        return self.current.config

    def validate_tokens(self, config, values):
        try:
            tokens = service_tokens(config, values)
        except ValueError as exc:
            raise FlowError("invalid_config", str(exc)) from None
        if not tokens and self.current.env.get(self.config.service.token_env):
            raise FlowError("invalid_config", "Stop and start the daemon to remove authentication")

    def describe(self):
        def redact(data):
            if isinstance(data, list):
                return [redact(item) for item in data]
            if not isinstance(data, dict):
                return data
            return {
                key: (
                    {"keep": True}
                    if key in self.token_keys
                    or re.search("token|password|secret|api.?key|credential|private.?key", key, re.I)
                    else redact(value)
                )
                for key, value in data.items()
            }

        env = {key: self.current.env[key] for key in self.editable_env if key in self.current.env}
        return dict(cli_args=redact(self.current.cli_args), env=redact(env), worker_id=self.service.wid)

    def preflight(self, env=None, cli_args=None) -> Launch:
        # A masked field can legitimately contain null. Only an absent path is invalid.
        missing = object()

        def keep(old, changes):
            if isinstance(changes, dict):
                if len(changes) == 1 and changes.get("keep") is True:
                    if old is missing:
                        raise FlowError("invalid_request", "No previous value to retain")
                    return old
                fields = old if isinstance(old, dict) else {}
                return {k: keep(fields.get(k, missing), v) for k, v in changes.items()}
            if isinstance(changes, list):
                items = old if isinstance(old, list) else []
                return [keep(items[i] if i < len(items) else missing, v) for i, v in enumerate(changes)]
            return changes

        # Omitted groups reuse the last successful launch. Each supplied object replaces
        # its entire group, even when empty. Only explicit {"keep": true} fields carry over.
        values = self.current.env
        if env is not None:
            if env.keys() - self.editable_env:
                raise FlowError("invalid_request", "Environment variable not declared by application")
            # Preserve the process environment outside the application's editable keys.
            values = {k: v for k, v in self.current.env.items() if k not in self.editable_env}
            values.update({k: keep(self.current.env.get(k, missing), v) for k, v in env.items()})
        args = self.current.cli_args
        if cli_args is not None:
            args = {k: keep(self.current.cli_args.get(k, missing), v) for k, v in cli_args.items()}
        try:
            if not all(isinstance(v, str) and "\x00" not in v for v in values.values()):
                raise ValueError("Invalid environment value")
            # Replay CLI arguments and environment. The application rereads YAML on every attempt.
            pending = Launch.prepare(self.application, args, values, launch=self.paths.launch)
            config = pending.config
            if config.workspace != self.config.workspace:
                raise ValueError("Stop and start the daemon to change workspace")
            if config.service.token_env not in self.editable_env:
                raise ValueError("service.token_env must be declared in the launch environment")
            self.validate_tokens(config, values)
            # Budget for a complete handoff before taking the current worker offline.
            pending.worker_packet(uid(), {"port": 65535, "token": self.channel.local})
            return pending
        except (ValueError, TypeError, OSError, ImportError) as exc:
            raise FlowError("invalid_config", str(exc)) from None

    def activate(self, pending: Launch):
        self.current = pending
        self.token_keys.add(self.config.service.token_env)

    def notify(self, kind, row):
        self.events.append({"kind": kind, "task_id": row["task_id"], "origin": row["origin"]})

    def take_events(self):
        events = list(self.events)
        self.events.clear()
        return events

    async def dispatch(self, msg, local):
        op = msg["op"]
        if local:
            if op != "local":
                raise FlowError("forbidden")
            request = msg["request"]
            if request.get("action") == "stop":
                if request.keys() != {"action"}:
                    raise FlowError("invalid_request")
                self.stopping = True
                return {"state": "stopping"}
            req = ManageServiceRequest.validate(request)
            if req.action not in ("status", "restart"):
                raise FlowError("forbidden")
            return self.service.manage(req, local=True)
        if op == "heartbeat":
            return self.service.heartbeat(msg)
        if op == "confirm":
            return self.service.confirm(msg["restart_id"])
        if op == "schedules":
            return {"paused": self.store.paused(), "drained": self.service.drained}
        if op == "schedule":
            if self.service.state != "running":
                raise FlowError("stale_worker")
            self.store.pause(msg["name"], msg["paused"])
            return True
        if op == "active":
            return self.store.tasks.active()
        caller = Caller(**msg["caller"])
        if op == "ack":
            self.store.tasks.acknowledge(msg["task_id"], None)
            return True
        if op == "submit":
            job = msg["origin"].get("job")
            cfg = self.config.jobs.get(job)
            if not cfg or not cfg.enabled:
                raise FlowError("forbidden")
            return self.tasks.submit(caller, msg["name"], msg["args"], msg["origin"])
        if op == "task":
            return self.tasks.manage(ManageTaskRequest.validate(msg["request"]), caller)
        if op == "service" and caller.protocol in {"http", "mcp", "websocket"}:
            request = ManageServiceRequest.validate(msg["request"])
            if caller.custom_route and request.action == "restart":
                raise FlowError("forbidden")
            return self.service.manage(request)
        raise FlowError("forbidden")

    async def maintenance(self):
        me = psutil.Process()
        cleanup = 0
        while not self.stopping:
            identities = {"daemon": (me.pid, me.create_time()), **self.tasks.live}
            if self.service.worker:
                identities["worker"] = self.service.worker
            try:
                self.tasks.recheck()
                await asyncio.to_thread(self.sampler.sample, identities)
                if time.monotonic() >= cleanup:
                    self.tasks.prune()
                    await asyncio.to_thread(prune_logs, self.paths, self.config.logging, set(self.tasks.runners))
                    cleanup = time.monotonic() + self.config.daemon.cleanup_interval
            except Exception as exc:
                self.logger.warning("daemon maintenance %s", type(exc).__name__)
            await asyncio.sleep(2)

    async def run(self):
        if os.name != "posix":
            raise FlowError("unsupported_platform", "The daemon requires a POSIX system")
        import fcntl

        root = self.paths.daemon
        if self.paths.instance and root.parent.is_symlink():
            raise FlowError("unsafe_workspace")
        root.mkdir(exist_ok=True, parents=True, mode=0o700)
        if root.is_symlink() or any(p.is_symlink() for p in root.iterdir()):
            raise FlowError("unsafe_workspace")
        root.chmod(0o700)
        with (root / "daemon.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise FlowError("already_running") from None
            self.logger = file_logger(self.paths, self.config.logging)
            self.store = Store(root / "state.db")
            self.service = ServiceManager(self)
            self.tasks = TaskManager(self)
            self.tasks.recover()
            loop = asyncio.get_running_loop()
            for sig in (signal.SIGTERM, signal.SIGINT):
                loop.add_signal_handler(sig, setattr, self, "stopping", True)
            await self.channel.start()
            maintenance = asyncio.create_task(self.maintenance())
            try:
                await self.service.monitor()
            finally:
                self.stopping = True
                maintenance.cancel()
                await asyncio.gather(maintenance, return_exceptions=True)
                await asyncio.gather(self.service.stop(), self.tasks.close())
                await self.channel.close()
                self.store.close()
                for h in self.logger.handlers:
                    h.close()
