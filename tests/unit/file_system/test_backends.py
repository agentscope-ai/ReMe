"""One file contract for Local and SQLite, plus SQLite durability and atomicity."""

import asyncio
import codecs
import sqlite3
import threading

import pytest
import pytest_asyncio

from reme.components.file_system import CallScope
from reme.components.storage import LocalStorage, SQLiteStorage
from tests.unit.file_system_support import open_filesystem
from reme.core.context import ApplicationContext
from reme.schema.file_path import BackendPath
from reme.schema.file_system import FileSystemError, WriteCondition
from reme.schema.storage_config import LocalStorageConfig, StorageConfig
from reme.schema.shell import EditRequest, ReadRequest, ShellRequest, WriteRequest

ROOT = "remefs://"


def config(workspace):
    return dict(app_context=ApplicationContext(workspace_dir=str(workspace)), storage_options={"name": "files"})


def grants():
    return CallScope(read_paths=[ROOT], write_paths=[ROOT])


@pytest_asyncio.fixture(params=["local", "sqlite"])
async def backend_fs(request, tmp_path):
    options = (
        config(tmp_path)
        if request.param == "sqlite"
        else {"app_context": ApplicationContext(workspace_dir=str(tmp_path))}
    )
    cls = SQLiteStorage if request.param == "sqlite" else LocalStorage
    async with open_filesystem(cls, **options) as fs:
        result = await fs.shell(ShellRequest(cmd=f"mkdir {ROOT}digest"), scope=grants())
        assert result.exit_code == 0, result
        yield fs


@pytest.mark.asyncio
async def test_backends_share_read_edit_append_and_conflict_contract(backend_fs):
    fs, scope, path = backend_fs, grants(), ROOT + "digest/a.md"
    created = await fs.write(WriteRequest(path=path, content="old\r\n"), scope=scope)
    doc = await fs.read(ReadRequest(path=path), scope=scope)
    assert doc.content == "old\r\n" and doc.version == created.version
    listed = [entry async for entry in fs.storage.iterdir(BackendPath(("digest",)))]
    assert [entry.version for entry in listed] == [doc.version]
    edited = await fs.edit(EditRequest(path=path, old="old", new="new", expected_version=doc.version), scope=scope)
    assert edited.atomic and edited.version != doc.version
    with pytest.raises(FileSystemError) as error:
        await fs.write(
            WriteRequest(path=path, content="bad", mode="replace", expected_version=doc.version), scope=scope
        )
    assert error.value.code == "file_conflict"
    await fs.write(WriteRequest(path=path, content="tail", mode="append"), scope=scope)
    assert (await fs.read(ReadRequest(path=path), scope=scope)).content == "new\r\ntail"


@pytest.mark.asyncio
async def test_backends_share_recursive_copy_rename_and_delete(backend_fs):
    cmd = (
        f"mkdir -p {ROOT}digest/a/nested; printf kept > {ROOT}digest/a/nested/a.md; "
        f"cp -r {ROOT}digest/a {ROOT}digest/b; mv {ROOT}digest/b {ROOT}digest/c; rm -r {ROOT}digest/a"
    )
    result = await backend_fs.shell(ShellRequest(cmd=cmd), scope=grants())
    assert result.exit_code == 0, result
    doc = await backend_fs.read(ReadRequest(path=ROOT + "digest/c/nested/a.md"), scope=grants())
    assert doc.content == "kept"
    result = await backend_fs.shell(ShellRequest(cmd=f"rmdir {ROOT}digest/c"), scope=grants())
    assert result.error["code"] == "not_empty"
    result = await backend_fs.shell(ShellRequest(cmd=f"rm -r {ROOT}digest/c; ls {ROOT}digest"), scope=grants())
    assert result.exit_code == 0 and not result.stdout


@pytest.mark.asyncio
async def test_backend_chunk_reads_detect_concurrent_replacement(backend_fs):
    fs, scope, path = backend_fs, grants(), ROOT + "digest/large.bin"
    await fs.write(WriteRequest(path=path, content="a" * 180000), scope=scope)
    backend = fs.storage
    name = BackendPath(("digest", "large.bin"))
    stream = backend.read_bytes(name)
    try:
        assert len(await anext(stream)) == 65536
        await fs.write(WriteRequest(path=path, content="replacement", mode="replace"), scope=scope)
        assert b"".join([chunk async for chunk in backend.read_bytes(name)]) == b"replacement"
        with pytest.raises(FileSystemError) as error:
            async for _ in stream:
                pass
        assert error.value.code == "file_conflict"
    finally:
        await stream.aclose()


@pytest.mark.asyncio
async def test_backend_preserves_original_binary_encoding(backend_fs):
    fs, scope, path = backend_fs, grants(), ROOT + "digest/encoded.md"
    backend = fs.storage
    raw = codecs.BOM_UTF16_LE + "你好 old\r\n".encode("utf-16-le")
    await backend.write_bytes(BackendPath(("digest", "encoded.md")), raw, condition=WriteCondition("missing"))
    await fs.edit(EditRequest(path=path, old="old", new="new"), scope=scope)
    assert b"".join([chunk async for chunk in backend.read_bytes(BackendPath(("digest", "encoded.md")))]) == (
        codecs.BOM_UTF16_LE + "你好 new\r\n".encode("utf-16-le")
    )


@pytest.mark.asyncio
async def test_backend_mutations_obey_scope_and_root_protection(backend_fs):
    fs = backend_fs
    scope = CallScope(read_paths=[ROOT + "digest"], write_paths=[ROOT + "digest"])
    for path in (ROOT + "secret.md", "remefs://other/digest/a.md"):
        with pytest.raises(FileSystemError) as error:
            await fs.write(WriteRequest(path=path, content="bad"), scope=scope)
        assert error.value.code == "permission_denied"
    for command in (f"rm -r {ROOT}", f"mv {ROOT} {ROOT}moved"):
        result = await fs.shell(ShellRequest(cmd=command), scope=grants())
        assert result.exit_code == 2 and not result.changed_paths


@pytest.mark.asyncio
async def test_sqlite_persists_after_close_and_exports_uri_metadata(tmp_path):
    async with open_filesystem(SQLiteStorage, **config(tmp_path)) as fs:
        await fs.write(WriteRequest(path=ROOT + "中文.md", content="persisted"), scope=grants())
        backend = fs.storage
    assert backend._connection is backend._executor is None
    async with open_filesystem(SQLiteStorage, **config(tmp_path)) as fs:
        doc = await fs.read(ReadRequest(path=ROOT + "中文.md"), scope=grants())
        assert doc.content == "persisted" and doc.model_dump(mode="json")["path"] == ROOT + "%E4%B8%AD%E6%96%87.md"
        result = await fs.shell(ShellRequest(cmd=f"stat {ROOT}%E4%B8%AD%E6%96%87.md"), scope=grants())
        assert result.exit_code == 0 and '"path": "remefs://' in result.stdout


@pytest.mark.asyncio
async def test_sqlite_version_condition_is_atomic_across_connections(tmp_path):
    async with (
        open_filesystem(SQLiteStorage, **config(tmp_path)) as first,
        open_filesystem(SQLiteStorage, **config(tmp_path)) as second,
    ):
        created = await first.write(WriteRequest(path=ROOT + "a.md", content="original"), scope=grants())
        results = await asyncio.gather(
            *(
                fs.write(
                    WriteRequest(path=ROOT + "a.md", content=text, mode="replace", expected_version=created.version),
                    scope=grants(),
                )
                for fs, text in ((first, "one"), (second, "two"))
            ),
            return_exceptions=True,
        )
        assert sum(isinstance(item, FileSystemError) for item in results) == 1
        assert next(item for item in results if isinstance(item, FileSystemError)).code == "file_conflict"
        assert (await first.read(ReadRequest(path=ROOT + "a.md"), scope=grants())).content in ("one", "two")


@pytest.mark.asyncio
async def test_sqlite_large_files_are_yielded_in_bounded_chunks(tmp_path):
    async with open_filesystem(SQLiteStorage, **config(tmp_path)) as fs:
        payload = "z" * 230000
        await fs.write(WriteRequest(path=ROOT + "large.md", content=payload), scope=grants())
        backend = fs.storage
        chunks = [chunk async for chunk in backend.read_bytes(BackendPath(("large.md",)))]
        assert all(len(chunk) <= 65536 for chunk in chunks) and b"".join(chunks).decode() == payload
        result = await fs.read(ReadRequest(path=ROOT + "large.md"), scope=grants())
        assert result.truncated and len(result.content.encode()) <= fs.limits.max_output_bytes


@pytest.mark.asyncio
async def test_sqlite_commit_during_cancellation_reports_durable_mutation(tmp_path, monkeypatch):
    async with open_filesystem(SQLiteStorage, **config(tmp_path)) as fs:
        entered, release = threading.Event(), threading.Event()
        backend = fs.storage
        original = backend._io

        async def delayed(function, *args):
            if function.__name__ != "write":
                return await original(function, *args)

            def commit(*values):
                receipt = function(*values)
                entered.set()
                assert release.wait(5)
                return receipt

            return await original(commit, *args)

        monkeypatch.setattr(backend, "_io", delayed)
        stop = asyncio.Event()
        task = asyncio.create_task(
            fs.shell(ShellRequest(cmd=f"echo saved > {ROOT}saved.md"), scope=grants().with_stop_event(stop))
        )
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            stop.set()
            await asyncio.sleep(0.01)
            assert not task.done()
        finally:
            release.set()
        result = await task
        assert result.exit_code == 130 and result.model_dump(mode="json")["changed_paths"] == [ROOT + "saved.md"]
    async with open_filesystem(SQLiteStorage, **config(tmp_path)) as fs:
        assert (await fs.read(ReadRequest(path=ROOT + "saved.md"), scope=grants())).content == "saved\n"


@pytest.mark.asyncio
async def test_local_and_sqlite_components_own_separate_storage(tmp_path):
    context = ApplicationContext(workspace_dir=str(tmp_path))
    async with (
        open_filesystem(app_context=context) as local,
        open_filesystem(SQLiteStorage, **config(tmp_path)) as sqlite,
    ):
        for fs, content in ((local, "local"), (sqlite, "sqlite")):
            await fs.write(WriteRequest(path=ROOT + "a.md", content=content), scope=grants())
        assert (await local.read(ReadRequest(path=ROOT + "a.md"), scope=grants())).content == "local"
        assert (await sqlite.read(ReadRequest(path=ROOT + "a.md"), scope=grants())).content == "sqlite"
        assert (tmp_path / "a.md").read_text() == "local"


@pytest.mark.asyncio
async def test_sqlite_rejects_foreign_databases_without_changing_them(tmp_path):
    path = tmp_path / "storage/sqlite/files.db"
    path.parent.mkdir(parents=True)
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE original (content TEXT)")
        connection.execute("INSERT INTO original VALUES ('keep')")
    fs = SQLiteStorage(app_context=ApplicationContext(workspace_dir=str(tmp_path)), name="files")
    with pytest.raises(FileSystemError) as error:
        await fs.start()
    assert error.value.code == "invalid_storage" and fs._connection is None
    with sqlite3.connect(path) as connection:
        assert connection.execute("SELECT content FROM original").fetchall() == [("keep",)]
        assert connection.execute("PRAGMA application_id").fetchone()[0] == 0


@pytest.mark.asyncio
async def test_sqlite_exclusive_create_and_rename_errors_leave_no_partial_updates(tmp_path):
    async with open_filesystem(SQLiteStorage, **config(tmp_path)) as fs:
        await fs.write(WriteRequest(path=ROOT + "source.md", content="source"), scope=grants())
        await fs.write(WriteRequest(path=ROOT + "target.md", content="target"), scope=grants())
        result = await fs.shell(ShellRequest(cmd=f"mv {ROOT}source.md {ROOT}target.md"), scope=grants())
        assert result.error["code"] == "already_exists" and not result.changed_paths
        for name, value in (("source.md", "source"), ("target.md", "target")):
            assert (await fs.read(ReadRequest(path=ROOT + name), scope=grants())).content == value
        with pytest.raises(FileSystemError):
            await fs.write(WriteRequest(path=ROOT + "target.md", content="bad"), scope=grants())
        await fs.write(WriteRequest(path=ROOT + "next.md", content="transaction recovered"), scope=grants())


def test_component_configuration_round_trips_and_rejects_invalid_locations(tmp_path):
    for cls, model, options in (
        (LocalStorage, LocalStorageConfig, {"path": "files"}),
        (SQLiteStorage, StorageConfig, {}),
    ):
        config_model = model.model_validate(options)
        assert model.model_validate(config_model.model_dump()) == config_model
        for invalid in ({"namespace": "deprecated"}, {"unexpected": True}, {"database": "somewhere.db"}):
            with pytest.raises(ValueError):
                cls(**options, **invalid)
    for name in ("../outside", ".", "/tmp/files", "nested/files"):
        with pytest.raises((ValueError, FileSystemError)):
            SQLiteStorage(name=name)


@pytest.mark.asyncio
async def test_missing_sqlite_module_does_not_disable_local_backend(tmp_path, monkeypatch):
    from reme.components.storage import sqlite as sqlite_backend

    original = sqlite_backend.importlib.import_module

    def missing(name):
        if name == "sqlite3":
            raise ImportError("sqlite3 unavailable")
        return original(name)

    monkeypatch.setattr(sqlite_backend.importlib, "import_module", missing)
    async with open_filesystem(app_context=ApplicationContext(workspace_dir=str(tmp_path))) as local:
        await local.write(WriteRequest(path=ROOT + "local.md", content="local works"), scope=grants())
    fs = SQLiteStorage(app_context=ApplicationContext(workspace_dir=str(tmp_path)), name="files")
    with pytest.raises(FileSystemError) as error:
        await fs.start()
    assert error.value.code == "missing_dependency" and fs._connection is None


@pytest.mark.asyncio
async def test_sqlite_does_not_repair_missing_durable_metadata(tmp_path):
    async with open_filesystem(SQLiteStorage, **config(tmp_path)) as fs:
        await fs.write(WriteRequest(path=ROOT + "a.md", content="keep"), scope=grants())
    database = tmp_path / "storage/sqlite/files.db"
    with sqlite3.connect(database) as connection:
        connection.execute("DELETE FROM metadata")
    with pytest.raises(FileSystemError) as error:
        async with open_filesystem(SQLiteStorage, **config(tmp_path)):
            pass
    assert error.value.code == "invalid_storage"
    with sqlite3.connect(database) as connection:
        assert connection.execute("SELECT * FROM metadata").fetchall() == []
        assert connection.execute("SELECT content FROM entries WHERE name='a.md'").fetchone()[0] == b"keep"


@pytest.mark.asyncio
async def test_sqlite_uses_shared_image_and_python_operations(tmp_path):
    import io

    from PIL import Image

    from reme.schema.python_execution import PythonRequest
    from reme.schema.shell import ViewImageRequest

    options = config(tmp_path)
    async with open_filesystem(SQLiteStorage, **options) as fs:
        image = io.BytesIO()
        Image.new("RGB", (8, 5), "green").save(image, format="PNG")
        backend = fs.storage
        await backend.write_bytes(BackendPath(("image.png",)), image.getvalue(), condition=WriteCondition("missing"))
        preview = await fs.view_image(ViewImageRequest(path=ROOT + "image.png"), scope=grants())
        assert (preview.width, preview.height) == (8, 5) and preview.image_url.startswith("data:image/png;base64,")
        await fs.write(WriteRequest(path=ROOT + "a.md", content="sqlite RPC"), scope=grants())
        code = f"""
from datetime import datetime

copied = reme.cp('{ROOT}a.md', '{ROOT}b.md')
assert copied.changed_paths == ['{ROOT}b.md']
assert datetime.fromisoformat(reme.stat('{ROOT}b.md').mtime)
print(reme.read('{ROOT}b.md').content)
reme.rm('{ROOT}b.md')
print(reme.read('{ROOT}a.md').path)
"""
        result = await fs.python(PythonRequest(code=code, execution_timeout=5), scope=grants())
        assert result.exit_code == 0 and result.stdout == "sqlite RPC\n" + ROOT + "a.md\n"
        assert result.model_dump(mode="json")["changed_paths"] == [ROOT + "b.md"]


@pytest.mark.asyncio
async def test_sqlite_accepts_async_byte_iterators_without_close_method(tmp_path):
    class Chunks:
        def __init__(self):
            self.parts = iter((b"async ", b"iterator"))

        def __aiter__(self):
            return self

        async def __anext__(self):
            value = next(self.parts, None)
            if value is None:
                raise StopAsyncIteration
            return value

    async with open_filesystem(SQLiteStorage, **config(tmp_path)) as fs:
        backend = fs.storage
        await backend.write_bytes(BackendPath(("a.md",)), Chunks(), condition=WriteCondition("missing"))
        assert (await fs.read(ReadRequest(path=ROOT + "a.md"), scope=grants())).content == "async iterator"


@pytest.mark.asyncio
@pytest.mark.parametrize("cls", [LocalStorage, SQLiteStorage])
async def test_storage_lifecycle_is_idempotent_and_restart_preserves_files(tmp_path, cls):
    storage = cls(app_context=ApplicationContext(workspace_dir=str(tmp_path)))
    path = BackendPath(("a.md",))
    try:
        await asyncio.gather(storage.start(), storage.start())
        await storage.write_bytes(path, b"durable", condition=WriteCondition("missing"))
        await asyncio.gather(storage.close(), storage.close())
        assert not storage.is_started and storage._executor is None
        await storage.start()
        assert b"".join([chunk async for chunk in storage.read_bytes(path)]) == b"durable"
    finally:
        await storage.close()


@pytest.mark.asyncio
async def test_sqlite_native_workspace_restrictions_fail_closed(tmp_path):
    from reme.core.context import RuntimeContext
    from reme.steps.file_system import ReadStep

    async with open_filesystem(SQLiteStorage, **config(tmp_path)) as fs:
        await fs.write(WriteRequest(path=ROOT + "a.md", content="virtual"), scope=grants())
        step = ReadStep(file_system=fs, read_paths=[ROOT])
        result = await step(RuntimeContext(path=ROOT + "a.md"))
        assert result.success
        for allowed in ([], ["a.md"], [tmp_path], "a.md"):
            result = await step(RuntimeContext(path=ROOT + "a.md", _allowed_paths=allowed))
            assert not result.success


@pytest.mark.asyncio
async def test_partial_patch_reports_only_committed_uris(backend_fs, monkeypatch):
    from reme.schema.shell import PatchRequest

    fs = backend_fs
    patch = (
        "*** Begin Patch\n*** Add File: digest/created.md\n+first\n"
        "*** Update File: digest/missing.md\n@@\n-old\n+new\n*** End Patch"
    )
    # This test checks mutation receipts. Native watchers independently report on-disk changes.
    if isinstance(fs.storage, LocalStorage):
        monkeypatch.setattr(fs.storage, "watch_external", lambda: None)
    changes = []
    unsubscribe = fs.subscribe(kinds={"content"}, source_dirs=[ROOT + "digest"], enqueue=changes.append)
    try:
        with pytest.raises(FileSystemError) as failure:
            await fs.apply_patch(PatchRequest(patch=patch), scope=grants())
        assert failure.value.as_dict()["details"]["changed_paths"] == [ROOT + "digest/created.md"]
        denied = patch.replace("missing.md", "other.md").replace("digest/other", "private/other")
        with pytest.raises(FileSystemError) as failure:
            await fs.apply_patch(
                PatchRequest(patch=denied), scope=CallScope(read_paths=[ROOT + "digest"], write_paths=[ROOT + "digest"])
            )
        assert failure.value.code == "permission_denied"
        committed = [str(path) for event in changes for path in event.paths]
        assert committed == [ROOT + "digest/created.md"]
    finally:
        unsubscribe()


@pytest.mark.asyncio
async def test_binary_session_closes_partially_read_stream(backend_fs, monkeypatch):
    from reme.schema.file_path import RemePath

    path = RemePath.parse(ROOT + "digest/stream")
    storage = backend_fs.storage
    await backend_fs.write(WriteRequest(path=path, content="x" * 70000), scope=grants())
    read = storage.read_bytes
    closed = asyncio.Event()

    async def observed(relative):
        from contextlib import aclosing

        try:
            async with aclosing(read(relative)) as stream:
                async for chunk in stream:
                    yield chunk
        finally:
            closed.set()

    monkeypatch.setattr(storage, "read_bytes", observed)
    async with backend_fs.files(scope=grants()) as files:
        stream = files.read_bytes(path)
        assert len(await anext(stream)) == 65536 and not closed.is_set()
    assert closed.is_set()
    with pytest.raises(FileSystemError, match="ended"):
        await files.stat(path)
    await stream.aclose()


@pytest.mark.asyncio
async def test_local_storage_keeps_private_workspace_state_outside_remefs(tmp_path):
    context = ApplicationContext(workspace_dir=str(tmp_path), agent_dir="private/agents")
    (tmp_path / "private" / "agents").mkdir(parents=True)
    (tmp_path / "private" / "agents" / "secret").write_bytes(b"private")
    (tmp_path / "storage").mkdir()
    (tmp_path / ".reme.lock").touch()
    async with LocalStorage(app_context=context) as storage:
        assert {info.path.parts[-1] async for info in storage.iterdir(BackendPath(()))} == {"private"}
        assert not [info async for info in storage.iterdir(BackendPath(("private",)))]
        for parts in ((".REME.lock",), ("storage",), ("private", "agents", "secret")):
            with pytest.raises(FileSystemError, match="reserved workspace path"):
                await storage.stat(BackendPath(parts))
        with pytest.raises(FileSystemError, match="reserved workspace path"):
            await storage.rename(BackendPath(("private",)), BackendPath(("public",)))


@pytest.mark.asyncio
async def test_shell_search_shares_globs_and_path_restrictions_across_storage(backend_fs):
    fs = backend_fs
    for name in ["a.py", "b.yml", "private.py", ".hidden"]:
        await fs.write(WriteRequest(path=f"{ROOT}digest/{name}", content="TODO\n"), scope=grants())
    scope = CallScope(read_paths=[f"{ROOT}digest/{name}" for name in ("a.py", "b.yml")])
    result = await fs.shell(ShellRequest(cmd="rg --files --hidden remefs://digest | sort"), scope=scope)
    assert result.stdout.splitlines() == ["remefs://digest/a.py", "remefs://digest/b.yml"]
    result = await fs.shell(ShellRequest(cmd="rg --glob '*.{py,yml}' TODO remefs://digest | wc -l"), scope=scope)
    assert result.exit_code == 0 and result.stdout == "2\n"
