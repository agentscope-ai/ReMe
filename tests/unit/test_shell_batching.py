"""Bounded reads, full scans and demand-driven pipeline behavior."""

import asyncio
import os
import threading
from collections.abc import AsyncIterator
from contextlib import aclosing
from contextvars import ContextVar
from dataclasses import dataclass
from unittest.mock import patch

import pytest

from benchmark.performance.fixtures import BACKENDS, ROOT, project
from reme.core.schema.file_path import RemePath
from reme.core.schema.file_system_error import FileSystemError
from reme.plugins.file_system import CallScope, ReadOnlyTree
from reme.plugins.file_system.components.storage import LocalStorage, SQLiteStorage
from reme.plugins.file_system.schema import FileBlob
from reme.plugins.file_system.schema.shell import ShellRequest
from reme.plugins.file_system.schema import WriteCondition


async def put(storage, name, data):
    await storage.write_bytes(ROOT.child(name), data, condition=WriteCondition())


@dataclass
class PlainIterator(AsyncIterator):
    stream: AsyncIterator

    async def __anext__(self):
        return await anext(self.stream)


async def test_snapshot_accepts_plain_storage_iterators(tmp_path, monkeypatch):
    async with project(LocalStorage, tmp_path) as (fs, scope):
        await put(fs.storage, "note", b"live")
        for method in ("iterdir", "read_bytes"):
            read = getattr(fs.storage, method)
            monkeypatch.setattr(fs.storage, method, lambda path, read=read: PlainIterator(read(path)))
        root = RemePath.parse("remefs://project/pinned")
        note = root.child("note")
        snapshot = ReadOnlyTree(fs.storage, {root: {note: FileBlob.from_bytes(note, b"pinned", "v1")}})
        mounted = CallScope(read_paths=scope.read_paths, write_paths=scope.read_paths, snapshot=snapshot)
        assert mounted.allows(root.parent.child("note"), write=True)
        assert not any(mounted.allows(p, write=True) for p in (root.parent, root, note))
        async with fs.files(scope=mounted) as files:
            assert [item.path.name async for item in files.iterdir(root.parent)] == ["note", "pinned"]
            assert await files.collect(root.parent.child("note")) == b"live"
            assert await files.collect(note) == b"pinned"


async def test_file_session_closes_each_paused_reader_once_even_on_failure(tmp_path, monkeypatch):
    closed = []

    class Reader(PlainIterator):
        async def aclose(self):
            await self.stream.aclose()
            closed.append(self)
            if len(closed) == 1:
                raise RuntimeError("close failed")

    async with project(LocalStorage, tmp_path) as (fs, scope):
        await put(fs.storage, "note", b"live")
        read = fs.storage.read_bytes
        monkeypatch.setattr(fs.storage, "read_bytes", lambda path: Reader(read(path)))
        with pytest.raises(RuntimeError, match="close failed"):
            async with fs.files(scope=scope) as files:
                streams = [files.read_bytes("remefs://project/note") for _ in range(2)]
                for stream in streams:
                    assert await anext(stream) == b"live"
        assert len(closed) == 2 and closed[0] is not closed[1]
        for stream in streams:
            await stream.aclose()
        assert len(closed) == 2
        with pytest.raises(FileSystemError, match="file session has ended"):
            await files.collect("remefs://project/note")


@pytest.mark.parametrize("shutdown", ["session", "component", "external", "finalizer"])
async def test_session_releases_paused_streams_in_their_own_context(tmp_path, monkeypatch, shutdown):
    current = ContextVar("current", default=None)

    async def read(path):
        token = current.set(path)
        try:
            yield b"note"
        finally:
            if shutdown == "finalizer":
                await fs.close()
            current.reset(token)

    async with project(LocalStorage, tmp_path) as (fs, scope), asyncio.timeout(5):
        monkeypatch.setattr(fs.storage, "read_bytes", read)
        opened = asyncio.Event()

        async def consume():
            try:
                async with fs.files(scope=scope) as files:
                    stream = files.read_bytes("remefs://project/note")
                    assert await anext(stream) == b"note"
                    opened.set()
                    if shutdown == "component":
                        await fs.close()
                    if shutdown == "external":
                        await asyncio.Future()
            finally:
                assert current.get() is None

        if shutdown == "external":
            consumer = asyncio.create_task(consume())
            await opened.wait()
            await fs.close()
            with pytest.raises(asyncio.CancelledError):
                await consumer
        else:
            await consume()
        assert not fs._active


@pytest.mark.parametrize("kind", ["wc", "jq"])
async def test_engine_closes_input_once_on_early_exit(tmp_path, kind):
    current = ContextVar("current", default=None)

    async def data():
        token = current.set("note")
        try:
            yield b"123\n"
        finally:
            current.reset(token)

    class Reader(PlainIterator):
        closes = 0

        async def aclose(self):
            self.closes += 1
            await self.stream.aclose()

    source = Reader(data())

    async def named():
        yield "remefs://project/note", source

    async with project(LocalStorage, tmp_path) as (fs, scope), fs.files(scope=scope) as files:
        if kind == "wc":
            run = fs.engine.run(kind, {}, files.call, source=source)
        else:
            run = fs.engine.run(kind, {"program": "."}, files.call, files=named())
        async with aclosing(run.batches()) as batches:
            await anext(batches)  # Open the operation.
            await anext(batches)  # First input batch for wc, file header for jq.
        assert source.closes == 1
        assert current.get() is None
        assert not fs.engine.streams and not fs.engine.pending


@pytest.mark.parametrize("backend", BACKENDS)
async def test_scan_batches_and_short_circuit(tmp_path, backend):
    async with project(backend, tmp_path) as (fs, scope):
        storage = fs.storage
        for index in range(67):
            await put(storage, f"{index:02}.md", f"line {index}\n".encode())
        with patch.object(storage, "read_small_files", wraps=storage.read_small_files) as bulk:
            result = await fs.shell(ShellRequest(cmd="rg -n line remefs://project"), scope=scope)
            assert result.exit_code == 0 and not result.truncated
            assert sorted(result.stdout.splitlines()) == [
                f"remefs://project/{index:02}.md:1:line {index}" for index in range(67)
            ]
            assert [len(call.args[0]) for call in bulk.await_args_list] == [32, 32, 3]
            bulk.reset_mock()
            result = await fs.shell(ShellRequest(cmd="rg line remefs://project | wc -l"), scope=scope)
            assert result.exit_code == 0 and result.stdout == "67\n"
            assert [len(call.args[0]) for call in bulk.await_args_list] == [32, 32, 3]
            bulk.reset_mock()
            for cmd, count in [
                ("rg line remefs://project | head -n 5", 5),
                ("rg -q line remefs://project", 1),
                ("cat remefs://project/*.md | head -n 1", 1),
                ("cat remefs://project/*.md | grep -l line", 1),
                ("cat remefs://project/*.md | grep line | head -n 1", 1),
            ]:
                with patch.object(storage, "read_bytes", wraps=storage.read_bytes) as stream:
                    result = await fs.shell(ShellRequest(cmd=cmd), scope=scope)
                    assert result.exit_code == 0 and stream.call_count == count
            bulk.assert_not_awaited()


@pytest.mark.parametrize("backend", BACKENDS)
async def test_mixed_inputs_and_authorization(tmp_path, backend):
    async with project(backend, tmp_path) as (fs, scope):
        storage = fs.storage
        await put(storage, "a", b"")
        await put(storage, "b", b"prefix")
        await put(storage, "c", "中文\n".encode("utf-16"))
        await put(storage, "d", b"\0binary\n")
        await put(storage, "e", b"x\n" * 32767 + b"a" + "中\nend\n".encode())
        await put(storage, "f", b"end")
        request = ShellRequest(cmd="cat remefs://project/a remefs://project/b remefs://project/c | sort -u")
        assert (await fs.shell(request, scope=scope)).stdout == "prefix中文\n"
        request = ShellRequest(cmd="rg -n 'end|binary|中文|a中' remefs://project")
        result = await fs.shell(request, scope=scope)
        assert sorted(result.stdout.splitlines()) == [
            "remefs://project/c:1:中文",
            "remefs://project/e:32768:a中",
            "remefs://project/e:32769:end",
            "remefs://project/f:1:end",
        ]
        narrow = CallScope(read_paths=["remefs://project/f"])
        with patch.object(storage, "read_small_files", wraps=storage.read_small_files) as bulk:
            result = await fs.shell(request, scope=narrow)
            assert result.stdout == "remefs://project/f:1:end\n"
            assert bulk.await_args.args[0] == [ROOT.child("f")]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("key,limit", [("max_visited_files", 1), ("max_file_bytes", 3), ("max_total_read_bytes", 5)])
async def test_scan_budget(tmp_path, backend, key, limit):
    async with project(backend, tmp_path) as (fs, scope):
        for name in ("a", "b"):
            await put(fs.storage, name, b"hit\n")
        fs.limits = fs.limits.model_copy(update={key: limit})
        result = await fs.shell(ShellRequest(cmd="rg hit remefs://project"), scope=scope)
        assert result.exit_code == 2 and result.error["code"] == "limit_exceeded"
        assert result.stdout.count("hit") == (0 if key == "max_file_bytes" else 1)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("action", ["replace", "delete", "close"])
async def test_paused_reader_releases_resources(tmp_path, backend, action):
    async with project(backend, tmp_path) as (fs, _):
        storage = fs.storage
        path = ROOT.child("large")
        await put(storage, "large", b"x" * 400000)
        async with aclosing(storage.read_bytes(path)) as chunks:
            assert await anext(chunks) == b"x" * 65536
            if action == "close":
                await chunks.aclose()
            elif action == "delete":
                await storage.unlink(path)
            else:
                await put(storage, "large", b"replacement")
            if action != "close":
                with pytest.raises(FileSystemError) as error:
                    async for _ in chunks:
                        pass
                assert error.value.code in ("file_conflict", "not_found")
        await asyncio.wait_for(put(storage, "large", b"next"), timeout=5)
        if backend is SQLiteStorage:
            assert not await storage._io(lambda: storage._connection.in_transaction)


@pytest.mark.skipif(os.name == "nt", reason="requires unprivileged symlinks")
async def test_no_follow_on_batch_open(tmp_path):
    async with project(LocalStorage, tmp_path) as (fs, scope):
        await put(fs.storage, "a", b"public")
        link = tmp_path / "project" / "a"
        (tmp_path / "outside").write_bytes(b"secret")
        original = fs.storage.read_small_files

        async def swap(*args, **kwargs):
            link.unlink()
            link.symlink_to(tmp_path / "outside")
            return await original(*args, **kwargs)

        with patch.object(fs.storage, "read_small_files", swap):
            result = await fs.shell(ShellRequest(cmd="rg secret remefs://project"), scope=scope)
        assert result.error["code"] == "invalid_path" and not result.stdout


@pytest.mark.parametrize("backend", BACKENDS)
async def test_cancel_during_group_read(tmp_path, backend):
    async with project(backend, tmp_path) as (fs, scope):
        await put(fs.storage, "note", b"match\n")
        loop, started, release = asyncio.get_running_loop(), asyncio.Event(), threading.Event()
        read = fs.storage._read_small

        def paused(*args):
            loop.call_soon_threadsafe(started.set)
            assert release.wait(5)
            return read(*args)

        request = ShellRequest(cmd="rg match remefs://project")
        with patch.object(fs.storage, "_read_small", paused):
            task = asyncio.create_task(fs.shell(request, scope=scope))
            try:
                await asyncio.wait_for(started.wait(), timeout=5)
                task.cancel()
                await asyncio.sleep(0)
            finally:
                release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert not fs.engine.streams and not fs.engine.pending
        await put(fs.storage, "note", b"match again\n")
        assert (await fs.shell(request, scope=scope)).stdout == "remefs://project/note:match again\n"


async def test_sqlite_rejects_inconsistent_size(tmp_path):
    async with project(SQLiteStorage, tmp_path) as (fs, _):
        storage = fs.storage
        await put(storage, "a", b"ok")
        await put(storage, "b", b"x" * 100000)

        def corrupt_size():
            with storage._transaction():
                storage._connection.execute("UPDATE entries SET size=1 WHERE name='b'")

        await storage._io(corrupt_size)
        paths = [ROOT.child("a"), ROOT.child("b")]
        first, failure = await storage.read_small_files(paths, file_limit=16, byte_limit=32)
        assert first == b"ok" and failure.code == "file_conflict"
        with pytest.raises(FileSystemError) as error:
            await anext(storage.read_bytes(paths[1]))
        assert error.value.code == "file_conflict"
