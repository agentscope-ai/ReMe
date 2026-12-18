"""Bounded streams and an async driver for native file computation."""

import asyncio
import importlib
import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import aclosing

from ....schema.file_system import FileSystemError
from ....schema.shell import EngineConfig
from ....utils.concurrency import finish_cleanup


class EarlyClose(Exception):
    pass


class Pipe:
    def __init__(self, call):
        self.call = call
        self.chunks = deque()
        self.condition = asyncio.Condition()
        self.eof = False
        self.closed = False
        self.delivered = 0
        self.acknowledged = 0

    async def write(self, data):
        for offset in range(0, len(data), 65536):
            chunk = data[offset : offset + 65536]
            async with self.condition:
                await self.condition.wait_for(lambda: len(self.chunks) < 8 or self.closed)
                if self.closed:
                    raise EarlyClose()
                self.call.consume("max_pipe_bytes", len(chunk))
                self.chunks.append(chunk)
                sequence = self.delivered + len(self.chunks)
                self.condition.notify_all()
                # Requesting the next chunk acknowledges processing this one.
                # A reader that stops within a native batch closes instead.
                await self.condition.wait_for(lambda: self.acknowledged >= sequence or self.closed)
                if self.closed:
                    raise EarlyClose()

    async def finish(self):
        async with self.condition:
            self.eof = True
            self.condition.notify_all()

    def __aiter__(self):
        return self

    async def __anext__(self):
        async with self.condition:
            self.acknowledged = self.delivered
            self.condition.notify_all()
            await self.condition.wait_for(lambda: self.chunks or self.eof or self.closed)
            if self.closed or not self.chunks:
                raise StopAsyncIteration
            chunk = self.chunks.popleft()
            self.delivered += 1
            self.condition.notify_all()
            return chunk

    async def aclose(self):
        async with self.condition:
            self.closed = True
            self.chunks.clear()
            self.condition.notify_all()


class OutputCollector:
    def __init__(self, limit, *, keep_tail=False):
        self.limit, self.data, self.truncated = limit, bytearray(), False
        self.keep_tail = keep_tail

    async def write(self, data):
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


OPERATIONS = frozenset(
    (
        "search line_select head tail wc cut uniq sort diff digest tr nl paste comm "
        "base64 hex format sequence sed jq awk"
    ).split()
)
OPERATION_LIMITS = frozenset(
    "max_record_bytes max_sort_bytes max_sort_records max_pattern_bytes max_diff_bytes max_diff_lines max_multi_inputs "
    "max_program_bytes max_program_instructions max_vm_steps max_vm_stack max_value_depth max_json_value_bytes "
    "max_generated_records max_numeric_digits max_format_width".split()
)


async def close_source(source):
    if close := getattr(source, "aclose", None):
        await close()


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
            return await self.engine.step(getattr(self.stream, method), *args)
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

    async def _feed(self, source, input_index=None):
        stopped = False
        try:
            async for chunk in source:
                if not isinstance(chunk, bytes):
                    raise FileSystemError("invalid_input", "engine input must be bytes")
                offset = 0
                while offset < len(chunk):
                    piece = chunk[offset : offset + self.engine.config.input_chunk_bytes]
                    batch = (
                        await self._step("feed", piece)
                        if input_index is None
                        else await self._step("feed_input", input_index, piece)
                    )
                    consumed = batch.consumed
                    if consumed == 0 and not batch.busy and not batch.done:
                        raise FileSystemError("engine_protocol", "native engine made no progress")
                    offset += consumed
                    async for batch in self._batches(batch):
                        yield batch
                    stopped = batch.done
                    if stopped:
                        return
        finally:
            await close_source(source)

    async def batches(self):
        engine, call = self.engine, self.call
        limits = {name: getattr(call.limits, name) for name in OPERATION_LIMITS}
        limits["max_output_bytes"] = call.limits.max_pipe_bytes

        async def open_stream():
            self.stream = await engine.step(engine.native.open, self.kind, self.config, limits)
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
                async for label, source in self.files:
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
            piece = tails[index][: self.engine.config.input_chunk_bytes]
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
    def __init__(self, config: EngineConfig):
        self.config = config
        self.pool = None
        self.native = None
        self.streams = set()
        self.pending = set()
        self.slots = asyncio.Semaphore(config.max_pending_steps)

    async def start(self):
        try:
            module = importlib.import_module("reme_engine")
        except ImportError as exc:
            raise FileSystemError("engine_dependency", "install the matching reme-engine package") from exc
        info = module.engine_info()
        if not OPERATIONS <= set(info.supported_operations) or "file_computation" not in info.supported_features:
            raise FileSystemError("engine_dependency", "reme-engine lacks required file-computation capabilities")
        self.pool = ThreadPoolExecutor(max_workers=self.config.max_workers, thread_name_prefix="reme-file-engine")
        self.native = await self.step(module.RemeEngine, self.config.native_limits())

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
        limits = {name: getattr(call.limits, name) for name in OPERATION_LIMITS}
        key = json.dumps([kind, config, limits], sort_keys=True, separators=(",", ":"), allow_nan=False)
        if key not in call.native_validations:
            call.native_validations[key] = asyncio.create_task(self.step(self.native.validate, kind, config, limits))
        await call.native_validations[key]

    def run(self, kind, config, call, **inputs) -> EngineRun:
        return EngineRun(self, kind, config, call, **inputs)

    async def close(self):
        if self.pending:
            await asyncio.gather(*self.pending, return_exceptions=True)
        for stream in tuple(self.streams):
            await self.step(stream.close)
        self.streams.clear()
        if self.native is not None:
            await self.step(self.native.close)
            self.native = None
        if self.pool is not None:
            await asyncio.to_thread(self.pool.shutdown, wait=True)
            self.pool = None
