"""SFTP operations against an isolated loopback server with no shell access."""

import asyncio
import json
import os
from contextlib import asynccontextmanager

import asyncssh
import pytest
import pytest_asyncio

from reme.schema.file_system_error import FileSystemError


@pytest_asyncio.fixture
async def sftp_app(storage_workspace):
    start, project = storage_workspace
    async with start() as app:
        yield app, project


@pytest.mark.asyncio
@pytest.mark.parametrize("cached", [False, True])
async def test_sftp_directory_moves_invalidate_nested_versions(sftp_app, cached):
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
    unchanged = json.loads(await shell(f"stat {other}"))["version"]
    moved = json.loads(await shell(f"stat {incoming}"))["version"]
    old = json.loads(await shell(f"stat {path}"))["version"]
    await shell(f"mv {root}/work {root}/prev")
    await shell(f"mv {root}/next {root}/work")
    rejected = await app.run_job("shell", cmd=f"echo stale | tee --expected-version '{old}' {path}")
    assert not rejected.success
    assert rejected.metadata["reme_shell"]["error"]["code"] == "file_conflict"
    assert not rejected.metadata["reme_shell"]["changed_paths"]
    assert await shell(f"cat {path}") == "NEW\n"
    assert await shell(f"cat {root}/prev/nested/note.md") == "OLD\n"
    # Reuse the source name without a second ReMe rename or write to change its revision.
    replacement = project / "next/nested/note.md"
    replacement.parent.mkdir(parents=True)
    replacement.write_bytes(b"ALT\n")
    os.utime(replacement, (1700000000, 1700000000))
    assert json.loads(await shell(f"stat {incoming}"))["version"] != moved
    current = json.loads(await shell(f"stat {path}"))["version"]
    assert current != old
    await shell(f"echo fresh | tee --expected-version '{current}' {path}")
    await shell(f"echo valid | tee --expected-version '{unchanged}' {other}")


@pytest.mark.asyncio
async def test_sftp_closes_matching_mode_before_rename(sftp_app, monkeypatch):
    app, project = sftp_app
    note = project / "note.md"
    note.write_bytes(b"old\n")
    note.chmod(0o666)
    handles = []
    server = asyncssh.SFTPServer
    fstat, rename = server.fstat, server.posix_rename

    def writable_mode(self, handle):
        # Windows reports the same ordinary permissions for both writable files.
        attrs = asyncssh.SFTPAttrs.from_local(fstat(self, handle))
        attrs.permissions = note.stat().st_mode
        handles.append(handle)
        return attrs

    def rename_closed(self, source, target):
        if any(not handle.closed for handle in handles):
            raise asyncssh.SFTPPermissionDenied("cannot rename an open file")
        return rename(self, source, target)

    monkeypatch.setattr(server, "fstat", writable_mode)
    monkeypatch.setattr(server, "posix_rename", rename_closed)
    result = await app.run_job("shell", cmd="echo fresh > remefs://project/note.md")
    assert handles and result.success, result.answer
    assert note.read_bytes() == b"fresh\n"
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
    assert draft.read_bytes() == b"draft\n"
    listing = await app.run_job("shell", cmd=f"ls -a {root}/moved")
    assert listing.success and ".reme-notes" in listing.answer and draft.name not in listing.answer
    assert not (await app.run_job("shell", cmd=f"cat {root}/moved/{draft.name}")).success
    assert (await app.run_job("shell", cmd=f"cat {root}/moved/.reme-notes")).answer == "user file"
