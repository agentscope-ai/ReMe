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
from encodings.utf_8 import IncrementalDecoder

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
    capture_output: bool = field(default=False, kw_only=True)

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
            capture_output=self.capture_output and other.capture_output,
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
    """Keep complete command output or a preview with room for the last diagnostic."""

    consume_all = True

    def __init__(self, limits, *, complete):
        self.complete = complete
        self.limit = limits.max_pipe_bytes if complete else limits.display_bytes
        self.stdout = bytearray()
        self.stderr = bytearray()
        self.out_decoder = IncrementalDecoder(errors="replace")
        self.err_decoder = IncrementalDecoder(errors="replace")
        self.truncated = False

    def _check(self, size=0):
        if len(self.stdout) + len(self.stderr) + size > self.limit:
            if self.complete:
                raise FileSystemError("limit_exceeded", "command output exceeds max_pipe_bytes")
            self.truncated = True

    def check_write(self):
        # Measure both tails as at EOF without consuming bytes the next chunk may complete.
        if self.complete:
            tails = (decoder.getstate()[0] for decoder in (self.out_decoder, self.err_decoder))
            self._check(sum(len(tail.decode(errors="replace").encode()) for tail in tails))

    async def __call__(self, data):
        # Count UTF-8 replacement characters before the next command can write.
        data = self.out_decoder.decode(data).encode()
        self._check(len(data))
        self.stdout.extend(data[: self.limit - len(self.stdout)])

    async def write_stderr(self, data):
        data = self.err_decoder.decode(data).encode()
        self._check(len(data))
        self.stderr.extend(data[-self.limit :])
        del self.stderr[: -self.limit]

    def render(self, failure=None):
        out, err = self.stdout, self.stderr
        out.extend(self.out_decoder.decode(b"", final=True).encode())
        err.extend(self.err_decoder.decode(b"", final=True).encode())
        if failure is None:
            self._check()
        else:
            if err and not err.endswith(b"\n"):
                err += b"\n"
            err += failure.message.encode()
            self.truncated |= len(out) + len(err) > self.limit
            if self.complete and (self.truncated or failure.code == "limit_exceeded"):
                out = b""
        err = err[-self.limit :]
        return dict(
            stdout=out[: self.limit - len(err)].decode(errors="ignore"),
            stderr=err.decode(errors="ignore"),
            truncated=self.truncated,
        )


class Invocation:
    """Output and mutation receipt for a Job, Python command or transfer entry."""

    def __init__(self, scope, limits):
        self.scope = scope
        self.started = time.monotonic()
        self.output = OutputCollector(limits, complete=scope.capture_output)
        self.changed_paths: dict[RemePath, None] = {}
        self.command_kinds = {}
        self.stages = []

    def failure(self, exc):
        code = {"timeout": 124, "cancelled": 130}.get(exc.code, exc.details.get("exit_code", 2))
        return self.result(code, exc.as_dict(), failure=exc)

    def result(self, code, error=None, *, failure=None):
        return ShellResult(
            exit_code=code,
            error=error,
            timed_out=code == 124 and error is not None and error["code"] == "timeout",
            **self.output.render(failure),
            changed_paths=list(self.changed_paths),
            stages=self.stages,
            duration_ms=(time.monotonic() - self.started) * 1000,
        )


class ExecutionContext:
    def __init__(self, fs, scope, timeout):
        self.fs, self.limits = fs, fs.limits
        root = Invocation(scope, self.limits)
        self._root_output = root.output
        self._invocation = ContextVar("reme_file_invocation", default=root)
        self.deadline = root.started + timeout
        self.stopped = False
        self.finished = asyncio.Event()
        self.counts = defaultdict(int)
        self.stream_closers = {}
        self.closed = False
        self.command_plans = {}
        self.native_validations = {}
        self._stderr = ContextVar("reme_stderr", default=root.output.write_stderr)
        self.task = asyncio.current_task()
        # A previous TaskGroup in the caller may have handled a cancellation already.
        self.initial_cancellations = self.task.cancelling()
        self._watcher = asyncio.create_task(self._watch_stop()) if scope.stop_event is not None else None

    def redirect_stderr(self, writer):
        """Each stage runs in its own task. Its children inherit the selected sink."""
        self._stderr.set(writer)

    def stderr_is(self, writer):
        """Compare destinations after applying redirections in shell order."""
        return self._stderr.get() is writer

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

    def check_write(self):
        """A guest command can write while the enclosing script still has pending output."""
        self.check()
        self._root_output.check_write()
        output = self.invocation.output
        if output is not self._root_output:
            output.check_write()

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
        inner = Invocation(scope, self.limits)
        token = self._invocation.set(inner)
        sink = self._stderr.set(inner.output.write_stderr)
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
