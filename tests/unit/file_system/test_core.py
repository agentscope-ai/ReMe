import asyncio
import threading
from datetime import datetime, timezone

import pytest

from reme.components.file_system import BaseFileSystem, CallScope
from reme.core.context import ApplicationContext
from reme.schema.file_system import FileInfo, FileSystemCapabilities, FileSystemError, MutationReceipt
from reme.schema.shell import EngineConfig, ShellRequest


class MemoryFiles(BaseFileSystem):
    """A deliberately non-local backend implementing only the primitive contract."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.data = {".": None, "digest": None, "digest/a.md": b"TODO one\nTODO two\n", "digest/b.md": b"other\n"}
        self.revision = 0

    @property
    def capabilities(self):
        return FileSystemCapabilities(exclusive_create=True, atomic_replace=True, native_directories=True)

    async def _stat(self, path):
        if path not in self.data:
            raise FileSystemError("not_found", path)
        value = self.data[path]
        return FileInfo(
            path,
            "directory" if value is None else "file",
            len(value or b""),
            datetime.now(timezone.utc),
            str(self.revision),
        )

    async def _iterdir(self, path):
        prefix = "" if path == "." else path + "/"
        for key in sorted(self.data):
            if key != path and key.startswith(prefix) and "/" not in key[len(prefix) :]:
                yield await self._stat(key)

    async def _read_bytes(self, path):
        await self._stat(path)
        for byte in self.data[path]:
            yield bytes([byte])

    async def _write_bytes(self, path, data, *, condition):
        if condition.kind == "missing" and path in self.data:
            raise FileSystemError("already_exists", path)
        if condition.kind == "version" and condition.version != str(self.revision):
            raise FileSystemError("file_conflict", path)
        self.data[path] = data if isinstance(data, bytes) else b"".join([chunk async for chunk in data])
        self.revision += 1
        return MutationReceipt((path,), str(self.revision), True)

    async def _mkdir(self, path, *, parents=False):
        self.data[path] = None
        return MutationReceipt((path,))

    async def _unlink(self, path, *, expected_version=None):
        del self.data[path]
        return MutationReceipt((path,))

    async def _rmdir(self, path):
        del self.data[path]
        return MutationReceipt((path,))

    async def _rename(self, src, dst, *, overwrite=False, require_atomic=True):
        raise FileSystemError("unsupported_operation", "atomic rename is unavailable")


@pytest.mark.asyncio
async def test_minimal_backend_inherits_commands_and_real_native_computation(tmp_path):
    fs = MemoryFiles(
        app_context=ApplicationContext(workspace_dir=str(tmp_path)),
        engine={"input_chunk_bytes": 7, "output_chunk_bytes": 1024, "work_per_step": 3},
    )
    scope = CallScope.from_config(read_paths=["digest"], write_paths=["digest"])
    async with fs:
        for command, expected in [
            ("rg -n TODO digest | head -n 1", "digest/a.md:1:TODO one\n"),
            ("sed -n '2p' digest/a.md", "TODO two\n"),
            ("cat digest/a.md | wc -l", "2\n"),
            ("printf '%s\\n' b a | sort", "a\nb\n"),
        ]:
            result = await fs.shell(ShellRequest(cmd=command), scope=scope)
            assert result.exit_code == 0 and result.stdout == expected, result
        result = await fs.shell(ShellRequest(cmd="echo saved > digest/new.md"), scope=scope)
        assert result.changed_paths == ["digest/new.md"] and fs.data["digest/new.md"] == b"saved\n"
        for command in ("touch digest/a.md", "mv digest/a.md digest/c.md", "du digest"):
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
    scope = CallScope.from_config(read_paths=["digest/a/b"], write_paths=["digest/a/b"])
    result = await filesystem.shell(ShellRequest(cmd="mkdir -p digest/a/b"), scope=scope)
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
    original = filesystem._write_all

    def slow_write(descriptor, data):
        entered.set()
        assert release.wait(5)
        original(descriptor, data)

    monkeypatch.setattr(filesystem, "_write_all", slow_write)
    task = asyncio.create_task(filesystem.shell(ShellRequest(cmd="echo hello > digest/cancelled"), scope=scope))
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
    original = filesystem._os.replace

    def slow_replace(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        original(*args, **kwargs)

    monkeypatch.setattr(filesystem._os, "replace", slow_replace)
    task = asyncio.create_task(
        filesystem.shell(ShellRequest(cmd="echo hello > digest/published"), scope=scope.with_stop_event(stop))
    )
    assert await asyncio.to_thread(entered.wait, 5)
    stop.set()
    await asyncio.sleep(0.01)
    assert not task.done()
    release.set()
    result = await task
    assert result.exit_code == 130 and result.changed_paths == ["digest/published"]
    assert (filesystem.workspace_path / "digest/published").read_bytes() == b"hello\n"
