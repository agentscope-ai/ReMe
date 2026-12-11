"""Invocation-owned permissions, accounting, cancellation, and mutation journal."""

import asyncio
import time
from collections import defaultdict
from dataclasses import dataclass, field, replace
from contextlib import suppress
from pathlib import PurePosixPath, PureWindowsPath

from ....schema.file_system import FileSystemError, MutationReceipt


def logical_path(raw: str) -> str:
    if not isinstance(raw, str) or not raw or "\0" in raw or "\\" in raw or raw.startswith(("/", "~")):
        raise FileSystemError("invalid_path", "expected a workspace-relative POSIX path")
    if PureWindowsPath(raw).anchor or ".." in raw.split("/"):
        raise FileSystemError("invalid_path", "path escapes are not allowed")
    return str(PurePosixPath(raw))


def inside(path, root):
    return root == "." or path == root or path.startswith(root + "/")


def _paths(values):
    if not isinstance(values, (list, tuple)):
        raise FileSystemError("invalid_scope", "path grants must be a list")
    return tuple(dict.fromkeys(logical_path(path) for path in values))


@dataclass(frozen=True)
class CallScope:
    read_paths: tuple[str, ...] = ()
    write_paths: tuple[str, ...] = ()
    commands: frozenset[str] | None = None
    ops: frozenset[str] | None = None
    stop_event: asyncio.Event | None = field(default=None, compare=False)

    def __post_init__(self):
        if self.stop_event is not None and not isinstance(self.stop_event, asyncio.Event):
            raise FileSystemError("invalid_scope", "stop_event must be an asyncio.Event")
        object.__setattr__(self, "read_paths", _paths(self.read_paths))
        object.__setattr__(self, "write_paths", _paths(self.write_paths))
        for name in ("commands", "ops"):
            value = getattr(self, name)
            if value is not None:
                if not isinstance(value, (list, tuple, set, frozenset)) or any(not isinstance(x, str) for x in value):
                    raise FileSystemError("invalid_scope", f"{name} must be a collection of names")
                object.__setattr__(self, name, frozenset(value))
        if any(not any(inside(path, root) for root in self.read_paths) for path in self.write_paths):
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
            grants = _paths(allowed)
        except FileSystemError:
            grants = ()

        def intersection(roots):
            return tuple(
                dict.fromkeys(a if inside(a, b) else b for a in roots for b in grants if inside(a, b) or inside(b, a))
            )

        return replace(self, read_paths=intersection(self.read_paths), write_paths=intersection(self.write_paths))

    def allows(self, path, *, write=False, navigation=False):
        roots = self.write_paths if write else self.read_paths
        return any(inside(path, root) or (navigation and inside(root, path)) for root in roots)

    def require(self, raw, *, write=False, navigation=False):
        path = logical_path(raw)
        if not self.allows(path, write=write, navigation=navigation):
            raise FileSystemError("permission_denied", f"path is not authorized: {path}")
        return path


class ExecutionContext:
    def __init__(self, fs, scope, timeout):
        self.fs, self.scope, self.limits = fs, scope, fs.limits
        self.started = time.monotonic()
        self.deadline = self.started + timeout
        self.stopped = False
        self.counts = defaultdict(int)
        self.changed_paths = []
        self.stages = []
        self.variables = {}
        self.cursors = {}
        self.command_plans = {}
        self.native_validations = {}
        self.stdout = self.stderr = None
        self.task = asyncio.current_task()
        # A previous TaskGroup in the caller may have handled a cancellation already.
        self.initial_cancellations = self.task.cancelling()

    def check(self):
        if (
            self.stopped
            or self.task.cancelling() > self.initial_cancellations
            or self.scope.stop_event is not None
            and self.scope.stop_event.is_set()
        ):
            raise FileSystemError("cancelled", "file-system call was stopped")
        if time.monotonic() >= self.deadline:
            raise FileSystemError("timeout", "file-system call timed out")

    def consume(self, key, amount=1, *, maximum=None):
        self.check()
        limit = getattr(self.limits, key) if maximum is None else maximum
        value = self.counts[key] + amount
        if value > limit:
            raise FileSystemError("limit_exceeded", f"{key} exceeded")
        self.counts[key] = value

    def record(self, paths):
        for path in paths:
            if path not in self.changed_paths:
                self.changed_paths.append(path)

    async def mutate(self, operation):
        from ....utils.async_utils import finish_cleanup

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
                        self.record(receipt.changed_paths)
                elif isinstance(error, FileSystemError):
                    self.record(error.details.get("changed_paths", ()))

    def stop(self):
        self.stopped = True
        if self.task is not None:
            self.task.cancel()
