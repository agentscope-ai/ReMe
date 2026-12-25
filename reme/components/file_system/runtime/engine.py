"""Bounded streams and an async driver for native file computation."""

import asyncio
import importlib
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import AsyncExitStack, aclosing
from dataclasses import dataclass

from ....schema.file_system import FileSystemError
from ....schema.shell import EngineConfig
from ....utils.concurrency import finish_cleanup


class EarlyClose(Exception):
    pass


def consumes_all(emit):
    """Unknown sinks, including command substitutions, remain demand-driven."""
    return getattr(emit, "consume_all", False)


class Pipe:
    def __init__(self, call, *, consume_all=False):
        self.consume_all = consume_all
        self.pending = bytearray()
        self.call = call
        self.chunk = None
        self.condition = asyncio.Condition()
        self.eof = False
        self.closed = False
        self.delivered = False

    async def __call__(self, data):
        for offset in range(0, len(data), 65536):
            chunk = data[offset : offset + 65536]
            if self.closed:
                raise EarlyClose()
            self.call.consume("max_pipe_bytes", len(chunk))
            if self.consume_all and len(chunk) < 65536:
                if len(self.pending) + len(chunk) > 65536:
                    await self._flush()
                self.pending.extend(chunk)
            else:
                await self._flush()
                await self._send(chunk)

    async def _flush(self):
        if self.pending:
            data = bytes(self.pending)
            self.pending.clear()
            await self._send(data)

    async def _send(self, chunk):
        async with self.condition:
            if self.closed:
                raise EarlyClose()
            self.chunk = chunk
            self.condition.notify_all()
            # Requesting the next chunk acknowledges processing this one.
            # A reader that stops within a native batch closes instead.
            await self.condition.wait_for(lambda: self.chunk is None or self.closed)
            if self.closed:
                raise EarlyClose()

    async def finish(self):
        await self._flush()
        async with self.condition:
            self.eof = True
            self.condition.notify_all()

    def __aiter__(self):
        return self

    async def __anext__(self):
        async with self.condition:
            if self.delivered:
                self.chunk = None
                self.delivered = False
                self.condition.notify_all()
            await self.condition.wait_for(lambda: self.chunk is not None or self.eof or self.closed)
            if self.closed or self.chunk is None:
                raise StopAsyncIteration
            self.delivered = True
            return self.chunk

    async def aclose(self):
        async with self.condition:
            self.closed = True
            self.chunk = None
            self.pending.clear()
            self.condition.notify_all()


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


async def bytes_source(data):
    for offset in range(0, len(data), 65536):
        yield data[offset : offset + 65536]


async def close_source(source):
    if close := getattr(source, "aclose", None):
        await close()


@dataclass
class FileBatch:
    """Complete, already authorized text files with a bounded aggregate input size."""

    entries: list[tuple[str, bytes]]


class EngineRun:
    """A single-consumer computation; status is set after complete iteration."""

    def __init__(self, engine, kind, config, call, *, source=None, files=None, sources=None):
        self.engine, self.kind, self.config, self.call = engine, kind, config, call
        self.source, self.files, self.sources = source, files, sources
        self.status = None
        self.stream = None
        self.input_path = None

    async def _step(self, method, *args):
        self.call.check()
        try:
            function = getattr(self.stream, method) if isinstance(method, str) else method
            return await self.engine.step(function, *args)
        except FileSystemError as exc:
            if exc.code != "limit_exceeded" or self.input_path is None:
                raise
            details = {**exc.details, "path": self.input_path}
            raise FileSystemError(exc.code, f"{self.input_path}: {exc.message}", **details) from exc

    async def _batches(self, batch):
        while True:
            if batch.status is not None:
                self.status = batch.status
            yield batch
            if not batch.busy:
                break
            batch = await self._step("drain")

    def _frames(self, batch):
        while True:
            yield batch
            if not batch.busy:
                return batch
            batch = self.stream.drain()

    def _push(self, chunk):
        offset = 0
        while offset < len(chunk):
            piece = chunk[offset : offset + self.engine.input_chunk_bytes]
            batch = self.stream.feed(piece)
            if not batch.consumed and not batch.busy and not batch.done:
                raise FileSystemError("engine_protocol", "native engine made no progress")
            offset += batch.consumed
            batch = yield from self._frames(batch)
            if batch.done:
                return batch
        return None

    def _file_frames(self, files):
        for label, data in files.entries:
            self.input_path = label
            self.stream.begin_file(label)
            batch = yield from self._frames(self.stream.drain())
            if not batch.done and data:
                batch = yield from self._push(data)
            stop = batch is not None and batch.stop_scope == "operation"
            batch = yield from self._frames(self.stream.end_file())
            self.input_path = None
            if stop or batch.stop_scope == "operation":
                return

    @staticmethod
    def _advance(frames, size, pending):
        # Never run past a streaming consumer's next output. Bound work even
        # for a dense match or an engine configured with tiny input slices.
        events = consumed = 0
        for _ in range(128):
            batch = next(frames, None)
            if batch is None:
                return True
            pending.append(batch)
            events += len(batch.events)
            if size is not None:
                consumed += batch.consumed
                if not batch.busy and (consumed >= size or batch.done):
                    return True
            if batch.output or events >= (128 if size is None else 1) or batch.busy:
                break
        return False

    async def _drive(self, frames, *, size=None):
        while True:
            batches = []
            try:
                finished = await self._step(self._advance, frames, size, batches)
            except FileSystemError:
                # Preserve output from files completed before a later native error.
                for batch in batches:
                    yield batch
                raise
            for batch in batches:
                if batch.status is not None:
                    self.status = batch.status
                yield batch
            if finished:
                break

    async def _feed(self, source):
        try:
            async for chunk in source:
                if not isinstance(chunk, bytes):
                    raise FileSystemError("invalid_input", "engine input must be bytes")
                if not chunk:
                    continue
                async for batch in self._drive(self._push(chunk), size=len(chunk)):
                    yield batch
                if batch.done:
                    return
        finally:
            await close_source(source)

    async def batches(self):
        engine = self.engine

        async def open_stream():
            self.stream = await engine.step(engine.native.open, self.kind, self.config, engine.overrides)
            engine.streams.add(self.stream)

        opening = asyncio.create_task(open_stream())
        try:
            await asyncio.shield(opening)
            async for batch in self._batches(await self._step("drain")):
                yield batch
            stop = batch.stop_scope == "operation"
            if self.sources is not None:
                async for batch in self._multi():
                    yield batch
            elif self.files is not None and not stop:
                async for item in self.files:
                    if isinstance(item, FileBatch):
                        async for batch in self._drive(self._file_frames(item)):
                            yield batch
                        if batch.stop_scope == "operation":
                            break
                        continue
                    label, source = item
                    self.input_path = label if label != "-" else None
                    await self._step("begin_file", label)
                    async for batch in self._batches(await self._step("drain")):
                        yield batch
                    stop = batch.stop_scope == "operation"
                    if not batch.done:
                        async with aclosing(self._feed(source)) as batches:
                            async for batch in batches:
                                yield batch
                        stop = batch.stop_scope == "operation"
                    else:
                        await close_source(source)
                    async for batch in self._batches(await self._step("end_file")):
                        yield batch
                    self.input_path = None
                    if stop or batch.stop_scope == "operation":
                        break
            elif self.source is not None and not stop:
                async with aclosing(self._feed(self.source)) as batches:
                    async for batch in batches:
                        yield batch
            async for batch in self._batches(await self._step("finish")):
                yield batch
            if self.status is None:
                raise FileSystemError("engine_protocol", "native engine omitted its final status")
        finally:

            async def cleanup():
                try:
                    await opening
                finally:
                    await self._close()

            await finish_cleanup(cleanup())

    async def _close(self):
        sources = [source for source in (self.source, self.files, *(self.sources or [])) if source is not None]
        failures = await asyncio.gather(*(close_source(source) for source in sources), return_exceptions=True)
        if self.stream is not None:
            try:
                await self.engine.step(self.stream.close)
            finally:
                self.engine.streams.discard(self.stream)
        for failure in failures:
            if isinstance(failure, BaseException):
                raise failure

    async def _multi(self):
        iterators = [source.__aiter__() for source in self.sources]
        tails = [b""] * len(iterators)
        while (index := await self._step("wants")) is not None:
            if not tails[index]:
                try:
                    tails[index] = await anext(iterators[index])
                except StopAsyncIteration:
                    async for batch in self._batches(await self._step("end_input", index)):
                        yield batch
                    continue
                if not tails[index]:
                    continue
            piece = tails[index][: self.engine.input_chunk_bytes]
            batch = await self._step("feed_input", index, piece)
            tails[index] = tails[index][batch.consumed :]
            if not batch.consumed and not batch.busy and not batch.done:
                raise FileSystemError("engine_protocol", "native multi-input engine made no progress")
            async for batch in self._batches(batch):
                yield batch

    async def output(self):
        async with aclosing(self.batches()) as batches:
            async for batch in batches:
                if batch.events:
                    raise FileSystemError("engine_protocol", "byte operation returned structured events")
                if batch.output:
                    yield batch.output


class RustEngine:
    def __init__(self, config: EngineConfig, pipe_bytes):
        self.overrides = dict(config.operations)
        self.overrides["max_output_bytes"] = min(pipe_bytes, self.overrides.get("max_output_bytes", pipe_bytes))
        self.config = config
        self.pool = None
        self.native = None
        self.streams = set()
        self.pending = set()
        self.slots = asyncio.Semaphore(config.max_pending_steps)

    async def start(self, operations):
        try:
            module = importlib.import_module("reme_engine")
        except ImportError as exc:
            raise FileSystemError("engine_dependency", "install the matching reme-engine package") from exc
        info = module.engine_info()
        required_features = {"file_computation", "resolved_limits", "search_only_matching", "jq_slurp"}
        if not operations <= set(info.supported_operations) or not required_features <= set(info.supported_features):
            raise FileSystemError("engine_dependency", "reme-engine lacks required file-computation capabilities")
        engine_limits, self.operation_limits = module.RemeEngine.resolve_limits(self.config.limits, self.overrides)
        self.input_chunk_bytes = engine_limits["input_chunk_bytes"]
        self.max_streams = engine_limits["max_streams"]
        self.pool = ThreadPoolExecutor(max_workers=self.config.max_workers, thread_name_prefix="reme-file-engine")
        self.native = await self.step(module.RemeEngine, engine_limits)

    async def step(self, function, *args):
        async with self.slots:
            future = asyncio.get_running_loop().run_in_executor(self.pool, function, *args)
            self.pending.add(future)
            try:
                return await finish_cleanup(future)
            except Exception as exc:
                if hasattr(exc, "code"):
                    raise FileSystemError(exc.code.lower(), exc.message) from exc
                raise
            finally:
                self.pending.discard(future)

    async def validate(self, kind, config, call):
        call.check()
        key = json.dumps([kind, config], sort_keys=True, separators=(",", ":"), allow_nan=False)
        if key not in call.native_validations:
            call.native_validations[key] = asyncio.create_task(
                self.step(self.native.validate, kind, config, self.overrides)
            )
        await call.native_validations[key]

    def run(self, kind, config, call, **inputs) -> EngineRun:
        return EngineRun(self, kind, config, call, **inputs)

    async def close(self):
        if self.pool is not None:
            await finish_cleanup(self._shutdown())

    async def _shutdown(self):
        try:
            async with AsyncExitStack() as cleanup:
                cleanup.push_async_callback(asyncio.to_thread, self.pool.shutdown, wait=True)
                if self.native is not None:
                    cleanup.push_async_callback(self.step, self.native.close)
                if self.pending:
                    await asyncio.gather(*self.pending, return_exceptions=True)
                for stream in tuple(self.streams):
                    cleanup.push_async_callback(self.step, stream.close)
        finally:
            self.streams.clear()
            self.native = None
            self.pool = None
