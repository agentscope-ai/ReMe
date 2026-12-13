"""Invocation permissions, accounting, cancellation, and mutation journal."""

import asyncio
import time
from collections import defaultdict
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field, replace

from ....schema.file_path import PathGrant, RemePath
from ....schema.file_system import FileSystemError, MutationReceipt
from ....schema.storage import FileChange


def grants(values):
    if not isinstance(values, (list, tuple)):
        raise FileSystemError("invalid_scope", "path grants must be a list")
    return tuple(dict.fromkeys(value if isinstance(value, PathGrant) else PathGrant(value) for value in values))


def intersect_paths(left, right):
    return tuple(dict.fromkeys(result for a in left for b in right if (result := a.intersection(b))))


def _common_names(left, right):
    if left is None:
        return right
    return left if right is None else left & right


@dataclass(frozen=True)
class CallScope:
    read_paths: tuple[PathGrant, ...] = ()
    write_paths: tuple[PathGrant, ...] = ()
    commands: frozenset[str] | None = None
    ops: frozenset[str] | None = None
    stop_event: asyncio.Event | None = field(default=None, compare=False)
    nested_python: "CallScope | None" = None

    python_enabled: bool = True

    def __post_init__(self):
        if self.stop_event is not None and not isinstance(self.stop_event, asyncio.Event):
            raise FileSystemError("invalid_scope", "stop_event must be an asyncio.Event")
        object.__setattr__(self, "read_paths", grants(self.read_paths))
        object.__setattr__(self, "write_paths", grants(self.write_paths))
        for name in ("commands", "ops"):
            value = getattr(self, name)
            if value is not None:
                if not isinstance(value, (list, tuple, set, frozenset)) or any(not isinstance(x, str) for x in value):
                    raise FileSystemError("invalid_scope", f"{name} must be a collection of names")
                object.__setattr__(self, name, frozenset(value))
        if any(
            not any(root.covers(grant.path) and (root.recursive or not grant.recursive) for root in self.read_paths)
            for grant in self.write_paths
        ):
            raise FileSystemError("invalid_scope", "write paths must be within read paths")

    @classmethod
    def from_config(cls, *, read_paths=(), write_paths=(), commands=None, ops=None):
        return cls(read_paths, write_paths, commands, ops)

    def with_stop_event(self, event):
        return replace(self, stop_event=event)

    def restrict(self, allowed):
        if allowed is None:
            return self
        try:
            restrictions = grants(allowed)
        except FileSystemError:
            restrictions = ()

        return replace(
            self,
            read_paths=intersect_paths(self.read_paths, restrictions),
            write_paths=intersect_paths(self.write_paths, restrictions),
        )

    def intersect(self, other):
        return CallScope(
            read_paths=intersect_paths(self.read_paths, other.read_paths),
            write_paths=intersect_paths(self.write_paths, other.write_paths),
            commands=_common_names(self.commands, other.commands),
            ops=_common_names(self.ops, other.ops),
            stop_event=self.stop_event,
            python_enabled=self.python_enabled and other.python_enabled,
            nested_python=(
                self.nested_python.intersect(other.nested_python)
                if self.nested_python is not None and other.nested_python is not None
                else None
            ),
        )

    def binding(self):
        def paths(grants):
            return [[str(grant.path), grant.recursive] for grant in grants]

        return {
            "read_paths": paths(self.read_paths),
            "write_paths": paths(self.write_paths),
            "commands": sorted(self.commands) if self.commands is not None else None,
            "ops": sorted(self.ops) if self.ops is not None else None,
            "python_enabled": self.python_enabled,
            "nested_python": self.nested_python.binding() if self.nested_python is not None else None,
        }

    @classmethod
    def from_binding(cls, data):
        return cls(
            read_paths=[PathGrant(path, recursive) for path, recursive in data["read_paths"]],
            write_paths=[PathGrant(path, recursive) for path, recursive in data["write_paths"]],
            commands=data["commands"],
            ops=data["ops"],
            python_enabled=data["python_enabled"],
            nested_python=cls.from_binding(data["nested_python"]) if data["nested_python"] is not None else None,
        )

    def require_available(self, current, tool):
        for name in ("read_paths", "write_paths"):
            for grant in getattr(self, name):
                if not any(root.intersection(grant) == grant for root in getattr(current, name)):
                    raise ValueError(f"{tool} lost {name} access to {grant.path}; start a new session")
        for name in ("commands", "ops"):
            before, now = getattr(self, name), getattr(current, name)
            if now is not None and (before is None or before - now):
                missing = ", ".join(sorted(before - now)) if before is not None else "unrestricted"
                raise ValueError(f"{tool} lost {name}: {missing}; start a new session")
        if self.python_enabled and not current.python_enabled or self.nested_python and not current.nested_python:
            raise ValueError(f"{tool} lost Python access; start a new session")
        if self.nested_python:
            self.nested_python.require_available(current.nested_python, tool + " python")

    def allows(self, path, *, write=False, navigation=False):
        path = RemePath.parse(path)
        roots = self.write_paths if write else self.read_paths
        return any(grant.covers(path) or navigation and grant.path.is_within(path) for grant in roots)

    def require(self, raw, *, write=False, navigation=False):
        path = RemePath.parse(raw)
        if not self.allows(path, write=write, navigation=navigation):
            raise FileSystemError("permission_denied", f"path is not authorized: {path}")
        return path


class ExecutionContext:
    def __init__(self, fs, scope, timeout):
        self.fs, self.limits = fs, fs.limits
        self.started = time.monotonic()
        self.deadline = self.started + timeout
        self.stopped = False
        self.finished = asyncio.Event()
        self.counts = defaultdict(int)
        self._scope_and_changes = ContextVar("reme_file_invocation", default=(scope, {}))
        self.images = []
        self.stages = []
        self.streams = set()
        self.closed = False
        self.command_plans = {}
        self.native_validations = {}
        self.stdout = self.stderr = None
        self._muted = ContextVar("reme_stderr_muted", default=False)
        self.task = asyncio.current_task()
        # A previous TaskGroup in the caller may have handled a cancellation already.
        self.initial_cancellations = self.task.cancelling()
        self._watcher = asyncio.create_task(self._watch_stop()) if scope.stop_event is not None else None

    def silence_stderr(self):
        """Mute only this pipeline task and its children, never the caller's collector."""
        self._muted.set(True)

    async def write_stderr(self, data):
        if self.stderr is not None and not self._muted.get():
            await self.stderr.write(data)

    async def _watch_stop(self):
        await self.scope.stop_event.wait()
        self.stop()

    async def close(self):
        if self._watcher is not None:
            self._watcher.cancel()
            with suppress(asyncio.CancelledError):
                await self._watcher
        for stream in tuple(self.streams):
            await stream.aclose()
        self.streams.clear()
        self.closed = True

    def check(self):
        if self.closed:
            raise FileSystemError("closed", "file session has ended")
        if self.stopped or self.scope.stop_event is not None and self.scope.stop_event.is_set():
            raise FileSystemError("cancelled", "file-system call was stopped")
        if self.task.cancelling() > self.initial_cancellations:
            raise asyncio.CancelledError
        if time.monotonic() >= self.deadline:
            raise FileSystemError("timeout", "file-system call timed out")

    def consume(self, key, amount=1, *, maximum=None):
        self.check()
        limit = getattr(self.limits, key) if maximum is None else maximum
        value = self.counts[key] + amount
        if value > limit:
            raise FileSystemError("limit_exceeded", f"{key} exceeded")
        self.counts[key] = value

    @property
    def scope(self) -> CallScope:
        return self._scope_and_changes.get()[0]

    @property
    def changed_paths(self) -> dict[RemePath, None]:
        return self._scope_and_changes.get()[1]

    @contextmanager
    def rpc_scope(self, scope):
        """Concurrent pipeline stages share budgets, but each RPC owns its permissions and receipt."""
        outer = self.changed_paths
        changes = {}
        token = self._scope_and_changes.set((scope, changes))
        try:
            yield
        except FileSystemError as exc:
            exc.details["changed_paths"] = list(changes)
            raise
        finally:
            outer.update(changes)
            self._scope_and_changes.reset(token)

    async def mutate(self, operation, kind, *, subtree=False):
        from ....utils.concurrency import finish_cleanup

        task = asyncio.create_task(operation)
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            task.cancel()
            with suppress(Exception, asyncio.CancelledError):
                await finish_cleanup(task)
            raise
        finally:
            if task.done() and not task.cancelled():
                error = task.exception()
                if error is None:
                    receipt = task.result()
                    if isinstance(receipt, MutationReceipt):
                        paths = receipt.changed_paths
                    else:
                        paths = ()
                elif isinstance(error, FileSystemError):
                    paths = tuple(error.details.get("changed_paths", ()))
                else:
                    paths = ()
                if paths:
                    for path in paths:
                        self.changed_paths[path] = None
                    change = FileChange(kind, tuple(paths), subtree)
                    for notify in tuple(self.fs.storage.subscriptions):
                        try:
                            notify(change)
                        except Exception:
                            self.fs.logger.exception("Failed to notify file change subscriber")

    def stop(self):
        self.stopped = True
        self.task.cancel()
