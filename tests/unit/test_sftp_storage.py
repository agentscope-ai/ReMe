"""SFTP operations against an isolated loopback server with no shell access."""

import asyncio
import os
import stat
from contextlib import asynccontextmanager

import asyncssh
import pytest
import pytest_asyncio

from reme.components.file_system import CallScope
from reme.schema.file_path import BackendPath
from reme.schema.file_system_error import FileSystemError
from reme.schema.storage import WriteCondition


@pytest_asyncio.fixture
async def sftp_app(storage_workspace):
    start, project = storage_workspace
    async with start() as app:
        yield app, project


@pytest.mark.asyncio
@pytest.mark.parametrize("cached", [False, True])
async def test_sftp_directory_moves_check_actual_content(sftp_app, cached):
    app, project = sftp_app
    root = "remefs://project"
    path = f"{root}/work/nested/note.md"

    async def shell(cmd):
        result = await app.run_job("shell", cmd=cmd)
        assert result.success, result.answer
        return result.answer

    for name, body in (("work", "OLD"), ("next", "NEW"), ("other", "REF")):
        note = project / name / "nested/note.md"
        note.parent.mkdir(parents=True)
        if cached:
            await shell(f"echo {body} > {root}/{name}/nested/note.md")
        else:
            note.write_bytes(f"{body}\n".encode())
        # SFTP v3 reports only whole seconds. Make the metadata collision deterministic.
        os.utime(note, (1700000000, 1700000000))

    other = f"{root}/other/nested/note.md"
    incoming = f"{root}/next/nested/note.md"
    fs = app.context.components["file_system"]["default"]
    scope = CallScope([root], [root])
    async with fs.files(scope=scope) as files:
        assert (await files.stat(path)).change_token is None
        unchanged = (await files.read_blob(other)).change_token
        moved = (await files.read_blob(incoming)).change_token
        old = (await files.read_blob(path)).change_token
    await shell(f"mv {root}/work {root}/prev")
    await shell(f"mv {root}/next {root}/work")
    async with fs.files(scope=scope) as files:
        with pytest.raises(FileSystemError) as conflict:
            await files.write_bytes(path, b"stale", condition=WriteCondition.match(old))
        assert conflict.value.code == "file_conflict" and not conflict.value.details.get("changed_paths")
    assert await shell(f"cat {path}") == "NEW\n"
    assert await shell(f"cat {root}/prev/nested/note.md") == "OLD\n"
    # Reuse the source name without a second ReMe rename or write to change its revision.
    replacement = project / "next/nested/note.md"
    replacement.parent.mkdir(parents=True)
    replacement.write_bytes(b"ALT\n")
    os.utime(replacement, (1700000000, 1700000000))
    async with fs.files(scope=scope) as files:
        assert (await files.read_blob(incoming)).change_token != moved
        current = (await files.read_blob(path)).change_token
        assert current != old
        await files.write_bytes(path, b"fresh\n", condition=WriteCondition.match(current))
        await files.write_bytes(other, b"valid\n", condition=WriteCondition.match(unchanged))


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", [0o600, 0o644, 0o666])
async def test_sftp_closes_source_before_rename(sftp_app, monkeypatch, mode):
    app, project = sftp_app
    note = project / "note.md"
    note.write_bytes(b"old\n")
    note.chmod(mode)
    handles = []
    server = asyncssh.SFTPServer
    open_file, rename = server.open, server.posix_rename

    def track_handle(self, path, flags, attrs):
        handle = open_file(self, path, flags, attrs)
        handles.append(handle)
        return handle

    def rename_closed(self, source, target):
        if any(not handle.closed for handle in handles):
            raise asyncssh.SFTPPermissionDenied("cannot rename an open file")
        if os.name != "nt":
            staged = project.parent.parent / os.fsdecode(source).lstrip("/")
            assert stat.S_IMODE(staged.parent.stat().st_mode) == 0o700
            assert stat.S_IMODE(staged.stat().st_mode) == mode
        return rename(self, source, target)

    monkeypatch.setattr(server, "open", track_handle)
    monkeypatch.setattr(server, "posix_rename", rename_closed)
    path = "remefs://project/note.md"
    result = await app.run_job("shell", cmd=f"sed -i 's/old/fresh/' {path}")
    assert result.success, result.answer
    assert note.read_bytes() == b"fresh\n"
    if os.name != "nt":
        assert stat.S_IMODE(note.stat().st_mode) == mode
    assert not list(project.glob(".reme-*"))


@pytest.mark.asyncio
@pytest.mark.skipif(os.name == "nt", reason="requires POSIX permissions")
@pytest.mark.parametrize("failure", ["chmod", "public_directory"])
async def test_sftp_failed_permission_setup_leaves_original(sftp_app, monkeypatch, failure):
    app, project = sftp_app
    note = project / "note.md"
    note.write_bytes(b"old")
    note.chmod(0o644)
    server = asyncssh.SFTPServer
    mkdir = server.mkdir

    def public_directory(self, path, attrs):
        attrs.permissions = 0o755
        return mkdir(self, path, attrs)

    def deny_chmod(self, handle, attrs):
        raise asyncssh.SFTPPermissionDenied("cannot set permissions")

    if failure == "chmod":
        monkeypatch.setattr(server, "fsetstat", deny_chmod)
    else:
        monkeypatch.setattr(server, "mkdir", public_directory)
    result = await app.run_job("shell", cmd="echo fresh > remefs://project/note.md")
    assert not result.success and not result.metadata["reme_shell"]["changed_paths"]
    assert result.metadata["reme_shell"]["error"]["code"] == "permission_denied"
    assert note.read_bytes() == b"old" and stat.S_IMODE(note.stat().st_mode) == 0o644
    assert not list(project.glob(".reme-*"))


@pytest.mark.asyncio
async def test_sftp_cleanup_failure_reports_published_file(sftp_app, monkeypatch):
    app, project = sftp_app
    path = "remefs://project/note.md"

    def deny_cleanup(self, path):
        raise asyncssh.SFTPPermissionDenied("cannot remove staging directory")

    monkeypatch.setattr(asyncssh.SFTPServer, "rmdir", deny_cleanup)
    result = await app.run_job("shell", cmd=f"echo fresh > {path}")
    assert not result.success
    assert result.metadata["reme_shell"]["changed_paths"] == [path]
    assert result.metadata["reme_shell"]["error"]["details"]["cleanup_failed"] is True
    assert (project / "note.md").read_bytes() == b"fresh\n"
    assert ".reme-" not in (await app.run_job("shell", cmd="ls -a remefs://project")).answer


@pytest.mark.asyncio
async def test_sftp_cancellation_during_cleanup_reports_published_file(sftp_app, monkeypatch):
    app, project = sftp_app
    storage = app.context.components["storage"]["remote"]
    change = storage._change
    cleaning, release = asyncio.Event(), asyncio.Event()

    async def pause(method, path, *args, **kwargs):
        if method == "rmdir":
            cleaning.set()
            await release.wait()
        return await change(method, path, *args, **kwargs)

    monkeypatch.setattr(storage, "_change", pause)
    path = BackendPath(("project", "note.md"))
    task = asyncio.create_task(storage.write_bytes(path, b"fresh", condition=WriteCondition()))
    try:
        await asyncio.wait_for(cleaning.wait(), 5)
        task.cancel()
    finally:
        release.set()
    with pytest.raises(FileSystemError) as error:
        await task
    assert error.value.code == "cancelled" and error.value.details["changed_paths"] == [path]
    assert (project / "note.md").read_bytes() == b"fresh"
    assert not list(project.glob(".reme-*"))


@pytest.mark.asyncio
async def test_sftp_cleanup_removes_directory_when_draft_is_missing(sftp_app, monkeypatch):
    app, project = sftp_app

    def lose_draft(self, source, target):
        (project.parent.parent / os.fsdecode(source).lstrip("/")).unlink()
        raise asyncssh.SFTPNoSuchFile("draft disappeared")

    monkeypatch.setattr(asyncssh.SFTPServer, "posix_rename", lose_draft)
    result = await app.run_job("shell", cmd="echo fresh > remefs://project/note.md")
    assert not result.success and not result.metadata["reme_shell"]["changed_paths"]
    assert result.metadata["reme_shell"]["error"]["code"] == "not_found"
    assert not list(project.glob(".reme-*"))


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["publish", "fail", "cancel"])
async def test_sftp_upload_guards_only_its_ancestors(sftp_app, monkeypatch, outcome):
    app, project = sftp_app
    root = "remefs://project"
    note = project / "work/nested/note.md"
    note.parent.mkdir(parents=True)
    note.write_bytes(b"original\n")
    (project / "work-other").mkdir()
    storage = app.context.components["storage"]["remote"]
    upload = storage._upload
    staged, release = asyncio.Event(), asyncio.Event()

    @asynccontextmanager
    async def pause(path, data):
        async with upload(path, data):
            staged.set()
            await release.wait()
            if outcome == "fail":
                raise FileSystemError("io_error", "upload interrupted")
            yield

    monkeypatch.setattr(storage, "_upload", pause)
    write = asyncio.create_task(app.run_job("shell", cmd=f"echo draft > {root}/work/nested/note.md"))
    try:
        await asyncio.wait_for(staged.wait(), 5)
        for name in ("work/nested", "work"):
            move = await asyncio.wait_for(app.run_job("shell", cmd=f"mv {root}/{name} {root}/moved"), 5)
            assert not move.success and move.metadata["reme_shell"]["error"]["code"] == "file_conflict"
            assert not move.metadata["reme_shell"]["changed_paths"]
        assert (await app.run_job("shell", cmd=f"mv {root}/work-other {root}/aside")).success
        listing = await app.run_job("shell", cmd=f"ls -a {root}/work/nested")
        assert listing.success and ".reme-" not in listing.answer
        if outcome == "cancel":
            write.cancel()
    finally:
        release.set()
        result = (await asyncio.gather(write, return_exceptions=True))[0]
    if outcome == "cancel":
        assert isinstance(result, asyncio.CancelledError)
    else:
        assert result.success == (outcome == "publish")
    assert note.read_bytes() == (b"draft\n" if outcome == "publish" else b"original\n")
    assert not list(project.rglob(".reme-*"))
    assert (await app.run_job("shell", cmd=f"mv {root}/work {root}/moved")).success


@pytest.mark.asyncio
async def test_failed_sftp_cleanup_keeps_only_the_draft_private(sftp_app, monkeypatch):
    app, project = sftp_app
    root = "remefs://project"
    (project / "work").mkdir()
    (project / "work/.reme-notes").write_bytes(b"user file")
    storage = app.context.components["storage"]["remote"]
    change = storage._change

    async def fail_publish_and_cleanup(method, path, *args, **kwargs):
        if method in ("rename", "unlink"):
            raise FileSystemError("io_error", "server unavailable")
        return await change(method, path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(storage, "_change", fail_publish_and_cleanup)
        result = await app.run_job("shell", cmd=f"echo draft > {root}/work/note")
    assert not result.success and not result.metadata["reme_shell"]["changed_paths"]
    assert result.metadata["reme_shell"]["error"]["details"]["cleanup_failed"] is True
    assert (await app.run_job("shell", cmd=f"mv {root}/work {root}/moved")).success
    (draft,) = [p for p in (project / "moved").iterdir() if p.name != ".reme-notes"]
    assert (draft / "data").read_bytes() == b"draft\n"
    listing = await app.run_job("shell", cmd=f"ls -a {root}/moved")
    assert listing.success and ".reme-notes" in listing.answer and draft.name not in listing.answer
    assert not (await app.run_job("shell", cmd=f"cat {root}/moved/{draft.name}")).success
    assert not (await app.run_job("shell", cmd=f"cat {root}/moved/{draft.name}/data")).success
    assert (await app.run_job("shell", cmd=f"cat {root}/moved/.reme-notes")).answer == "user file"


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["blob", "cp", "redirect"])
async def test_same_size_rewrite_during_sftp_read(sftp_app, monkeypatch, operation):
    app, project = sftp_app
    fs = app.context.components["file_system"]["default"]
    source = project / "source.md"
    target = project / "copy.md"
    source.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"keep")
    uri = "remefs://project/source.md"
    dest = "remefs://project/copy.md"

    def write(value):
        source.write_bytes(value * 131072)
        os.utime(source, (1700000000, 1700000000))

    write(b"A")
    reader = fs.storage._reader
    switched = False

    @asynccontextmanager
    async def replace_after_first_chunk(path):
        async with reader(path) as read:

            async def changing_read(size):
                nonlocal switched
                chunk = await read(size)
                if not switched and path.parts[-1] == source.name and chunk:
                    switched = True
                    write(b"B")
                return chunk

            yield changing_read

    monkeypatch.setattr(fs.storage, "_reader", replace_after_first_chunk)
    if operation == "blob":
        async with fs.files(scope=CallScope([uri])) as files:
            with pytest.raises(FileSystemError) as failure:
                await files.read_blob(uri)
            assert failure.value.code == "file_conflict"
    else:
        command = f"cp {uri} {dest}" if operation == "cp" else f"cat {uri} > {dest}"
        result = await app.run_job("shell", cmd=command)
        assert not result.success and result.metadata["reme_shell"]["error"]["code"] == "file_conflict"
        assert not result.metadata["reme_shell"]["changed_paths"]
    assert switched and target.read_bytes() == b"keep"


@pytest.mark.asyncio
async def test_sftp_verification_shares_read_budget(sftp_app, monkeypatch):
    app, project = sftp_app
    fs = app.context.components["file_system"]["default"]
    project.mkdir(parents=True, exist_ok=True)
    note = project / "note.md"
    note.write_bytes(b"original\n")
    cmd = "sed -i s/original/changed/ remefs://project/note.md"
    # Enough for reading once, then for a verified read, but not the conditional write.
    for limit in (9, 18):
        monkeypatch.setattr(fs, "limits", fs.limits.model_copy(update={"max_total_read_bytes": limit}))
        result = await app.run_job("shell", cmd=cmd)
        assert not result.success and result.metadata["reme_shell"]["error"]["code"] == "limit_exceeded"
        assert not result.metadata["reme_shell"]["changed_paths"]
        assert note.read_bytes() == b"original\n"
