import asyncio
import os
import re
import signal
import time
from collections import deque
from contextlib import contextmanager

import psutil

from ..config.environment import LaunchEnvironment
from ..config.loader import merge
from ..config.plan import RuntimePlan
from ..core import Caller
from ..core.logging import file_logger, prune_logs
from ..schema import FlowError, ManageServiceRequest, ManageTaskRequest
from ..schema.job import uid
from ..services.auth import service_tokens
from ..task import TaskCatalog
from .channel import Channel, encode
from .resources import Sampler
from .service_manager import ServiceManager
from .storage import Store
from .task_manager import TaskManager


@contextmanager
def worker_environment(values):
    """Make synchronous plan validation use exactly the proposed environment."""
    previous = dict(os.environ)
    try:
        os.environ.update(values)
        yield
    finally:
        for key in values.keys() - previous.keys():
            os.environ.pop(key, None)
        os.environ.update(previous)


class Supervisor:
    def __init__(self, cls, config, *, environment=None, cli_args=None):
        self.plan = config.for_application(cls) if isinstance(config, RuntimePlan) else cls.plan(config, True)
        self.application = cls
        self.cli_args = cli_args if cli_args is not None else config if isinstance(config, dict) else {}
        self.paths = self.plan.paths
        settings = self.plan.config
        self.bootstrap = {
            "module": cls.__module__,
            "name": cls.__name__,
            "plan": self.plan.payload,
        }
        self.channel = Channel(self.paths, self.dispatch)
        self.stopping = False
        self.events = deque(maxlen=256)
        self.config = settings
        self.environment = environment or LaunchEnvironment()
        self.token_keys = {self.config.service.token_env}
        self.editable_env = frozenset((*self.application.launch_env, *self.token_keys))
        self.child_env = {}
        self.child_env = self.resolve_environment()
        self.catalog = TaskCatalog(self.plan.registry)
        self.sampler = Sampler()

    def resolve_environment(self):
        values = self.environment.resolve()
        self.validate_tokens(self.config, values)
        return values

    def validate_tokens(self, config, values):
        try:
            tokens = service_tokens(config, values)
        except ValueError as exc:
            raise FlowError("invalid_config", str(exc)) from None
        if not tokens and self.child_env.get(self.config.service.token_env):
            raise FlowError("invalid_config", "Stop and start the daemon to remove authentication")

    def worker_packet(self, plan, worker_id, endpoint):
        return encode(self.bootstrap | {"plan": plan.payload, "endpoint": endpoint, "worker_id": worker_id})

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

        env = {key: self.child_env[key] for key in self.editable_env if key in self.child_env}
        return dict(cli_args=redact(self.cli_args), env=redact(env), worker_id=self.service.wid)

    def preflight(self, env, cli_args):
        def keep(old, changes) -> object:
            if changes == {"keep": True}:
                if old is None:
                    raise FlowError("invalid_request", "No previous value to retain")
                return old
            if isinstance(changes, dict):
                return {k: keep(old.get(k) if isinstance(old, dict) else None, v) for k, v in changes.items()}
            if isinstance(changes, list):
                return [
                    keep(old[i] if isinstance(old, list) and i < len(old) else None, v) for i, v in enumerate(changes)
                ]
            return changes

        if env.keys() - self.editable_env:
            raise FlowError("invalid_request", "Environment variable not declared by application")
        values = self.child_env | {k: keep(self.child_env.get(k), v) for k, v in env.items()}
        args = merge(self.cli_args, {k: keep(self.cli_args.get(k), v) for k, v in cli_args.items()})
        try:
            if not all(isinstance(v, str) and "\x00" not in v for v in values.values()):
                raise ValueError("Invalid environment value")
            # Replay CLI arguments and environment. The application rereads YAML on every attempt.
            with worker_environment(values):
                plan = self.application.plan(args, True, launch=self.paths.launch)
            if plan.config.workspace != self.config.workspace:
                raise ValueError("Stop and start the daemon to change workspace")
            if plan.config.service.token_env not in self.editable_env:
                raise ValueError("service.token_env must be declared in the launch environment")
            self.validate_tokens(plan.config, values)
            # Budget for a complete handoff before taking the current worker offline.
            self.worker_packet(plan, uid(), {"port": 65535, "token": self.channel.local})
            return plan, values, args
        except (ValueError, TypeError, OSError, ImportError) as exc:
            raise FlowError("invalid_config", str(exc)) from None

    def activate(self, pending):
        self.plan, self.child_env, self.cli_args = pending
        self.config = self.plan.config
        self.token_keys.add(self.config.service.token_env)
        self.bootstrap["plan"] = self.plan.payload
        self.catalog = self.tasks.catalog = TaskCatalog(self.plan.registry)
        self.tasks.cfg = self.config.daemon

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
        if op == "service" and caller.protocol in {"http", "mcp"}:
            return self.service.manage(ManageServiceRequest.validate(msg["request"]))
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
