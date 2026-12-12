import asyncio
import threading
from datetime import datetime, timezone

import pytest

from reme.components.file_system import CallScope
from reme.components.storage import BaseStorage
from tests.unit.file_system_support import open_filesystem
from reme.core.context import ApplicationContext
from reme.schema.file_path import BackendPath
from reme.schema.file_system_error import FileSystemError
from reme.schema.storage import BackendFileInfo, BackendMutationReceipt, StorageOperations
from reme.schema.shell import EngineConfig, ShellRequest


class MemoryStorage(BaseStorage):
    """A non-local backend that receives only BackendPath values."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.data = {
            BackendPath(): None,
            BackendPath(("digest",)): None,
            BackendPath(("digest", "a.md")): b"TODO one\nTODO two\n",
            BackendPath(("digest", "b.md")): b"other\n",
        }
        self.revision = 0

    guarantees = StorageOperations(exclusive_create=True, atomic_replace=True, version_check="optimistic")

    async def stat(self, path):
        assert isinstance(path, BackendPath)
        if path not in self.data:
            raise FileSystemError("not_found", "not found")
        value = self.data[path]
        return BackendFileInfo(
            path,
            "directory" if value is None else "file",
            len(value or b""),
            datetime.now(timezone.utc),
            str(self.revision),
        )

    async def iterdir(self, path):
        for key in sorted(self.data):
            if len(key.parts) == len(path.parts) + 1 and key.parts[:-1] == path.parts:
                yield await self.stat(key)

    async def read_bytes(self, path):
        await self.stat(path)
        for byte in self.data[path]:
            yield bytes([byte])

    async def write_bytes(self, path, data, *, condition):
        if condition.kind == "missing" and path in self.data:
            raise FileSystemError("already_exists", "already exists")
        if condition.kind == "version" and condition.version != str(self.revision):
            raise FileSystemError("file_conflict", "version changed")
        self.data[path] = data if isinstance(data, bytes) else b"".join([chunk async for chunk in data])
        self.revision += 1
        return BackendMutationReceipt((path,), str(self.revision), True)

    async def mkdir(self, path):
        self.data[path] = None
        return BackendMutationReceipt((path,))

    async def unlink(self, path, *, expected_version=None):
        del self.data[path]
        return BackendMutationReceipt((path,))

    async def rmdir(self, path):
        del self.data[path]
        return BackendMutationReceipt((path,))

    async def rename(self, src, dst, *, overwrite=False):
        raise FileSystemError("unsupported_operation", "atomic rename is unavailable")


@pytest.mark.asyncio
async def test_minimal_filesystem_inherits_commands_and_real_native_computation(tmp_path):
    context = open_filesystem(
        MemoryStorage,
        app_context=ApplicationContext(workspace_dir=str(tmp_path)),
        engine={"input_chunk_bytes": 7, "output_chunk_bytes": 1024, "work_per_step": 3},
    )
    scope = CallScope.from_config(read_paths=["remefs://digest"], write_paths=["remefs://digest"])
    async with context as fs:
        for command, expected in [
            ("rg -n TODO remefs://digest | head -n 1", "remefs://digest/a.md:1:TODO one\n"),
            ("sed -n '2p' remefs://digest/a.md", "TODO two\n"),
            ("cat remefs://digest/a.md | wc -l", "2\n"),
            ("printf '%s\\n' b a | sort", "a\nb\n"),
        ]:
            result = await fs.shell(ShellRequest(cmd=command), scope=scope)
            assert result.exit_code == 0 and result.stdout == expected, result
        result = await fs.shell(ShellRequest(cmd="echo saved > remefs://digest/new.md"), scope=scope)
        assert (
            result.model_dump(mode="json")["changed_paths"] == ["remefs://digest/new.md"]
            and fs.storage.data[BackendPath(("digest", "new.md"))] == b"saved\n"
        )
        for command in (
            "touch remefs://digest/a.md",
            "mv remefs://digest/a.md remefs://digest/c.md",
            "du remefs://digest",
        ):
            result = await fs.shell(ShellRequest(cmd=command), scope=scope)
            assert result.error["code"] == "unsupported_operation"
        assert fs.engine.native.active_streams == fs.engine.native.allocated_bytes == 0


@pytest.mark.parametrize(
    "config",
    [
        {"max_workers": True},
        {"input_chunk_bytes": 65537},
        {"max_vm_steps": 1},
        {"max_total_state_bytes": 1},
        {"max_pending_steps": 1},
    ],
)
def test_engine_configuration_rejects_invalid_or_host_only_fields(config):
    with pytest.raises(ValueError):
        EngineConfig.model_validate(config)


@pytest.mark.asyncio
async def test_parent_creation_does_not_create_unauthorized_ancestors(filesystem, tmp_path):
    scope = CallScope.from_config(read_paths=["remefs://digest/a/b"], write_paths=["remefs://digest/a/b"])
    result = await filesystem.shell(ShellRequest(cmd="mkdir -p remefs://digest/a/b"), scope=scope)
    assert result.exit_code == 2 and not (tmp_path / "digest/a").exists()


@pytest.mark.asyncio
async def test_busy_admission_and_native_stream_limits_do_not_leak(filesystem, scope):
    filesystem.limits.max_concurrent_calls = 1
    filesystem.limits.max_vm_steps = 1000000000
    task = asyncio.create_task(filesystem.shell(ShellRequest(cmd="awk 'BEGIN {while(1) x++}'"), scope=scope))
    await asyncio.sleep(0.005)
    with pytest.raises(FileSystemError, match="too many"):
        await filesystem.shell(ShellRequest(cmd="echo busy"), scope=scope)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert filesystem.engine.native.active_streams == filesystem.engine.native.allocated_bytes == 0


@pytest.mark.asyncio
async def test_cancel_during_staging_discards_the_unpublished_file(filesystem, scope, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    original = filesystem.storage._write_all

    def slow_write(descriptor, data):
        entered.set()
        assert release.wait(5)
        original(descriptor, data)

    monkeypatch.setattr(filesystem.storage, "_write_all", slow_write)
    task = asyncio.create_task(
        filesystem.shell(ShellRequest(cmd="echo hello > remefs://digest/cancelled"), scope=scope)
    )
    assert await asyncio.to_thread(entered.wait, 5)
    task.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not list((filesystem.workspace_path / "digest").iterdir())


@pytest.mark.asyncio
async def test_stop_during_atomic_publish_waits_and_reports_completed_mutation(filesystem, scope, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    stop = asyncio.Event()
    original = filesystem.storage._os.replace

    def slow_replace(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        original(*args, **kwargs)

    monkeypatch.setattr(filesystem.storage._os, "replace", slow_replace)
    task = asyncio.create_task(
        filesystem.shell(ShellRequest(cmd="echo hello > remefs://digest/published"), scope=scope.with_stop_event(stop))
    )
    assert await asyncio.to_thread(entered.wait, 5)
    stop.set()
    await asyncio.sleep(0.01)
    assert not task.done()
    release.set()
    result = await task
    assert result.exit_code == 130 and result.model_dump(mode="json")["changed_paths"] == ["remefs://digest/published"]
    assert (filesystem.workspace_path / "digest/published").read_bytes() == b"hello\n"


@pytest.mark.asyncio
async def test_three_read_methods_suffice_and_walk_reuses_listed_metadata(tmp_path):
    class ReadOnlyStorage(BaseStorage):
        stats = 0

        async def stat(self, path):
            self.stats += 1
            return BackendFileInfo(path, "directory", None, None, None)

        async def iterdir(self, path):
            yield BackendFileInfo(path.child("child"), "file", 4, None, None)

        async def read_bytes(self, path):
            yield b"file"

    scope = CallScope(read_paths=["remefs://"], write_paths=["remefs://"])
    async with open_filesystem(ReadOnlyStorage, app_context=ApplicationContext(workspace_dir=str(tmp_path))) as fs:
        async with fs.files(scope=scope) as files:
            assert [str(item.path) async for item in files.walk()] == ["remefs://", "remefs://child"]
            assert fs.storage.stats == 1
            assert await files.collect("remefs://child") == b"file"

            async def input_stream():
                pytest.fail("unsupported writes must be rejected before consuming input")
                yield b"data"

            with pytest.raises(FileSystemError) as failure:
                await files.write_bytes("remefs://child", input_stream())
            assert failure.value.code == "unsupported_operation"


@pytest.mark.asyncio
async def test_close_waits_for_file_calls_without_waiting_for_the_callers_next_work(filesystem, scope):
    active, resume = asyncio.Event(), asyncio.Event()

    async def caller():
        async with filesystem.files(scope=scope):
            active.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                pass
        await resume.wait()

    task = asyncio.create_task(caller())
    try:
        await active.wait()
        await asyncio.wait_for(filesystem.close(), 2)
        assert not task.done()
    finally:
        resume.set()
        await task


@pytest.mark.asyncio
async def test_nested_binary_session_uses_same_admission_rule_as_tools(filesystem, scope):
    async with filesystem.files(scope=scope) as files:
        with pytest.raises(FileSystemError, match="nested"):
            async with filesystem.files(scope=scope):
                pytest.fail("nested call acquired another budget")
        assert (await files.stat("remefs://daily")).kind == "directory"
    assert not filesystem._active


@pytest.mark.asyncio
@pytest.mark.parametrize("cmd", ["cp -r remefs://daily remefs://digest/copy", "rm -r remefs://daily"])
async def test_recursive_mutations_respect_depth_limit(filesystem, scope, tmp_path, cmd):
    folder = tmp_path / "daily" / "sub"
    folder.mkdir()
    source = folder / "deep.md"
    source.write_text("nested")
    filesystem.limits.max_depth = 1
    result = await filesystem.shell(ShellRequest(cmd=cmd), scope=scope)
    assert result.error["code"] == "limit_exceeded"
    assert source.read_text() == "nested"
    assert not (tmp_path / "digest/copy/sub/deep.md").exists()
