"""Invocation permissions, accounting, cancellation, and mutation journal."""

import asyncio
import time
from collections import defaultdict
from collections.abc import Callable
from contextlib import (
    AbstractAsyncContextManager,
    AsyncExitStack,
    contextmanager,
    suppress,
)
from contextvars import ContextVar
from dataclasses import dataclass, field, replace

from reme.core.schema.file_path import PathGrant, RemePath
from reme.core.schema.file_system_error import FileSystemError
from reme.plugins.file_system.schema.file_system import MutationReceipt
from reme.plugins.file_system.schema.shell import ShellResult, command_name
from reme.plugins.file_system.schema.storage import FileChange

from .files import ReadOnlyTree


def grants(values):
    if not isinstance(values, (list, tuple)):
        raise FileSystemError("invalid_scope", "path grants must be a list")
    return tuple(dict.fromkeys(value if isinstance(value, PathGrant) else PathGrant(value) for value in values))


def intersect_paths(left, right):
    return tuple(dict.fromkeys(result for a in left for b in right if (result := a.intersection(b))))


@dataclass(frozen=True)
class CallScope:
    read_paths: tuple[PathGrant, ...] = ()
    write_paths: tuple[PathGrant, ...] = ()
    commands: frozenset[str] | None = None
    stop_event: asyncio.Event | None = field(default=None, compare=False)
    nested_python: "CallScope | None" = None

    python_enabled: bool = True
    summary: RemePath | None = None
    snapshot: ReadOnlyTree | None = None
    image_digest: str | None = None
    write_guard: Callable[["ExecutionContext"], AbstractAsyncContextManager] | None = None

    def __post_init__(self):
        if self.stop_event is not None and not isinstance(self.stop_event, asyncio.Event):
            raise FileSystemError("invalid_scope", "stop_event must be an asyncio.Event")
        object.__setattr__(self, "read_paths", grants(self.read_paths))
        object.__setattr__(self, "write_paths", grants(self.write_paths))
        if self.snapshot:
            pinned = PathGrant(RemePath(self.snapshot.root.parts))
            if any(pinned.intersection(grant) for grant in self.write_paths):
                raise FileSystemError("invalid_scope", "write paths overlap a read-only snapshot")
        if self.commands is not None:
            if not isinstance(self.commands, (list, tuple, set, frozenset)) or not all(
                isinstance(name, str) for name in self.commands
            ):
                raise FileSystemError("invalid_scope", "commands must be a collection of names")
            object.__setattr__(self, "commands", frozenset(map(command_name, self.commands)))
        if any(
            not any(root.covers(grant.path) and (root.recursive or not grant.recursive) for root in self.read_paths)
            for grant in self.write_paths
        ):
            raise FileSystemError("invalid_scope", "write paths must be within read paths")

    def require_python(self):
        if not self.python_enabled or (self.nested_python is not None and not self.nested_python.python_enabled):
            raise FileSystemError("permission_denied", "Python orchestration is disabled")

    def allowed_commands(self, available):
        """An omitted list inherits the other grant. An empty list denies every command."""
        if self.commands is None:
            return available
        return self.commands if available is None else self.commands & available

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
            commands=self.allowed_commands(other.commands),
            stop_event=self.stop_event,
            python_enabled=self.python_enabled and other.python_enabled,
            summary=self.summary or other.summary,
            snapshot=self.snapshot or other.snapshot,
            image_digest=self.image_digest or other.image_digest,
            write_guard=self.write_guard or other.write_guard,
            nested_python=(
                self.nested_python.intersect(other.nested_python)
                if self.nested_python is not None and other.nested_python is not None
                else self.nested_python or other.nested_python
            ),
        )

    def allows(self, path, *, write=False, navigation=False):
        path = RemePath.parse(path)
        roots = self.write_paths if write else self.read_paths
        return any(grant.covers(path) or navigation and grant.path.is_within(path) for grant in roots)

    def require(self, raw, *, write=False, navigation=False):
        path = RemePath.parse(raw)
        if not self.allows(path, write=write, navigation=navigation):
            raise FileSystemError("permission_denied", f"path is not authorized: {path}")
        return path


class OutputCollector:
    consume_all = True

    def __init__(self, limit, *, keep_tail=False):
        self.limit, self.data, self.truncated = limit, bytearray(), False
        self.keep_tail = keep_tail

    async def __call__(self, data):
        remaining = self.limit - len(self.data)
        if self.keep_tail and len(data) > remaining:
            del self.data[: len(data) - remaining]
            self.data.extend(data[-self.limit :])
        else:
            self.data.extend(data[:remaining])
        self.truncated |= len(data) > remaining

    def text(self):
        encoded = self.data.decode("utf-8", errors="replace").encode()
        self.truncated |= len(encoded) > self.limit
        kept = encoded[-self.limit :] if self.keep_tail else encoded[: self.limit]
        return kept.decode("utf-8", errors="ignore")


def captured_output(stdout, stderr, limit, *, message=""):
    """Share the byte budget. Retain the final diagnostic even after a full stdout."""
    out = stdout.text().encode() if stdout is not None else b""
    err = stderr.text() if stderr is not None else ""
    if message:
        err += ("\n" if err and not err.endswith("\n") else "") + message
    diagnostic = err.encode()
    truncated = (
        len(out) + len(diagnostic) > limit
        or (stdout is not None and stdout.truncated)
        or (stderr is not None and stderr.truncated)
    )
    diagnostic = diagnostic[-limit:]
    return dict(
        stdout=out[: limit - len(diagnostic)].decode(errors="ignore"),
        stderr=diagnostic.decode(errors="ignore"),
        truncated=truncated,
    )


class Invocation:
    """Output and mutation receipt for a Job, Python command or transfer entry."""

    def __init__(self, scope, limit):
        self.scope = scope
        self.started = time.monotonic()
        self.stdout = OutputCollector(limit)
        self.stderr = OutputCollector(limit, keep_tail=True)
        self.changed_paths: dict[RemePath, None] = {}
        self.command_kinds = {}
        self.stages = []

    def result(self, code, error=None, *, message=""):
        return ShellResult(
            exit_code=code,
            error=error,
            timed_out=code == 124 and error is not None and error["code"] == "timeout",
            **captured_output(self.stdout, self.stderr, self.stdout.limit, message=message),
            changed_paths=list(self.changed_paths),
            stages=self.stages,
            duration_ms=(time.monotonic() - self.started) * 1000,
        )

    def failure(self, exc):
        code = {"timeout": 124, "cancelled": 130}.get(exc.code, exc.details.get("exit_code", 2))
        return self.result(code, exc.as_dict(), message=exc.message)


class ExecutionContext:
    def __init__(self, fs, scope, timeout):
        self.fs, self.limits = fs, fs.limits
        root = Invocation(scope, self.limits.display_bytes)
        self._invocation = ContextVar("reme_file_invocation", default=root)
        self.deadline = root.started + timeout
        self.stopped = False
        self.finished = asyncio.Event()
        self.counts = defaultdict(int)
        self.stream_closers = {}
        self.closed = False
        self.command_plans = {}
        self.native_validations = {}
        self._stderr = ContextVar("reme_stderr", default=root.stderr)
        self.task = asyncio.current_task()
        # A previous TaskGroup in the caller may have handled a cancellation already.
        self.initial_cancellations = self.task.cancelling()
        self._watcher = asyncio.create_task(self._watch_stop()) if scope.stop_event is not None else None

    def redirect_stderr(self, writer):
        """Each stage runs in its own task. Its children inherit the selected sink."""
        self._stderr.set(writer)

    async def write_stderr(self, data):
        writer = self._stderr.get()
        if writer is not None:
            await writer(data)

    async def _watch_stop(self):
        await self.scope.stop_event.wait()
        self.stop()

    async def close(self):
        """Release paused iterators in their original task, including on cancellation."""
        self.closed = True
        async with AsyncExitStack() as cleanup:
            for close in self.stream_closers.values():
                cleanup.push_async_callback(close)
            self.stream_closers.clear()
            if self._watcher is not None:
                self._watcher.cancel()
                await asyncio.wait((self._watcher,))
                if not self._watcher.cancelled():
                    self._watcher.result()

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

    def charge_read(self, size):
        self.consume("max_total_read_bytes", size)

    @property
    def invocation(self) -> Invocation:
        return self._invocation.get()

    @property
    def scope(self) -> CallScope:
        return self.invocation.scope

    @property
    def changed_paths(self) -> dict[RemePath, None]:
        return self.invocation.changed_paths

    @contextmanager
    def invocation_scope(self, scope):
        """Share limits and deadline while isolating diagnostics and committed paths."""
        outer = self.invocation
        inner = Invocation(scope, self.limits.display_bytes)
        token = self._invocation.set(inner)
        sink = self._stderr.set(inner.stderr)
        try:
            yield inner
        finally:
            outer.changed_paths.update(inner.changed_paths)
            self._stderr.reset(sink)
            self._invocation.reset(token)

    async def mutate(self, operation, kind, *, subtree=False):
        from reme.app.utils.concurrency import finish_cleanup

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
