"""Core workspace operations and public entry points."""

import asyncio
import base64
import json
import os
import stat
import subprocess
import sys
import zipfile
from io import BytesIO
from unittest.mock import AsyncMock

import httpx
import pytest
import yaml
from fastmcp import Client

from reme.components.client.transfer import TransferTool, local_files
from reme.components.file_system import CallScope
from reme.components.file_system.runtime.files import ScopedFileOps
from reme.components.file_system.transfer import DIRECTORY, FILE, run_transfer
from reme.schema.file_path import BackendPath
from reme.schema.file_system_error import FileSystemError
from reme.services import create_service


def test_unknown_workspace_directory_is_rejected(make_app):
    with pytest.raises(ValueError, match="sesion_dir"):
        make_app("default", sesion_dir="notes")


def test_cli_patch_from_stdin(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "reme.reme",
            "start",
            "config=file_system",
            "job=apply_patch",
            f"workspace_dir={tmp_path}",
            "enable_logo=false",
            "log_to_file=false",
            "log_to_console=true",
            "cli_json=true",
        ],
        input="*** Begin Patch\n*** Add File: remefs://project/cli.md\n+中文 $HOME\n*** End Patch\n".encode(),
        capture_output=True,
        check=True,
        timeout=60,
    )
    assert json.loads(result.stdout)["success"]
    assert result.stderr
    assert (tmp_path / "project/cli.md").read_bytes() == "中文 $HOME\n".encode()


@pytest.mark.asyncio
async def test_list_frontmatter_reads_visible_markdown_without_an_index(make_app, tmp_path):
    directory = tmp_path / "workspace/resource/mailer"
    (directory / "nested").mkdir(parents=True)
    (directory / "nested/other.md").write_text("hidden by depth")
    (directory / "skip.txt").write_text("not Markdown")
    (directory / "readme.MD").write_text("# No header")
    (directory / "broken.md").write_text("---\nname: [\n---\n")
    (directory / "a b.md").write_text(
        "---\nname: Mail\ndescription: Retry\npath: custom\nfilename: alias\ndate: 2026-01-02\n"
        "tags: [mail, retry]\nstatus: {count: 2, done: false, owner: null}\n---\nBody"
    )
    root = "remefs://resource/mailer"
    first = {
        "filename": "a b.md",
        "path": f"{root}/a%20b.md",
        "frontmatter": {
            "name": "Mail",
            "description": "Retry",
            "path": "custom",
            "filename": "alias",
            "date": "2026-01-02",
            "tags": ["mail", "retry"],
            "status": {"count": 2, "done": False, "owner": None},
        },
    }
    async with make_app(components={"file_system": {"default": {"read_only": True}}}) as app:
        result = await app.run_job("list_frontmatter", path=root)
        assert result.success
        assert result.answer["items"] == [
            first,
            {"filename": "broken.md", "path": f"{root}/broken.md", "frontmatter": {}},
            {"filename": "readme.MD", "path": f"{root}/readme.MD", "frontmatter": {}},
        ]
        limited = await app.run_job("list_frontmatter", path=root, _allowed_paths=["resource/mailer/a b.md"])
        assert limited.answer == {"items": [first]}
        assert (await app.run_job("list_frontmatter", path="remefs://resource")).answer == {"items": []}
        assert (await app.run_job("list_frontmatter", path=first["path"])).answer == {"items": [first]}
        for path in (root, first["path"]):
            assert not (await app.run_job("list_frontmatter", path=path, _allowed_paths=["project"])).success
        for name in ("skip.txt", "missing.md"):
            assert not (await app.run_job("list_frontmatter", path=f"{root}/{name}")).success


@pytest.mark.asyncio
async def test_list_frontmatter_single_file_skips_directory_scan(make_app, tmp_path):
    directory = tmp_path / "workspace/resource/mail"
    directory.mkdir(parents=True)
    (directory / "other.md").write_text("# Other")
    (directory / "one.MD").write_text("---\nactive: true\n---")
    root = "remefs://resource/mail"
    path = f"{root}/one.MD"
    async with make_app(components={"file_system": {"default": {"limits": {"max_entries": 1}}}}) as app:
        directory_result = await app.run_job("list_frontmatter", path=root)
        assert directory_result.metadata["file_system"]["error"]["code"] == "limit_exceeded"
        result = await app.run_job("list_frontmatter", path=path)
        assert result.answer == {"items": [{"filename": "one.MD", "path": path, "frontmatter": {"active": True}}]}


@pytest.mark.asyncio
async def test_list_frontmatter_stops_at_the_header(make_app, tmp_path):
    directory = tmp_path / "workspace/resource/mail"
    directory.mkdir(parents=True)
    # Split the closing delimiter across the first two storage chunks.
    header = b"\xef\xbb\xbf\r\n---\r\nname: Mail\r\ndescription: Retry\r\n"
    header += b"#".ljust(65536 - len(header) - 4) + b"\r\n---\r\n"
    body = b"x" * (512 * 1024)
    (directory / "a.md").write_bytes(header + body)
    (directory / "b.md").write_bytes(body)
    limits = {"max_total_read_bytes": 400 * 1024}
    async with make_app(components={"file_system": {"default": {"limits": limits}}}) as app:
        result = await app.run_job("list_frontmatter", path="remefs://resource/mail")
        assert result.success, result.answer
        assert [item["frontmatter"] for item in result.answer["items"]] == [
            {"name": "Mail", "description": "Retry"},
            {},
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize("storage", ["local", "sqlite"])
async def test_frontmatter_scalar_types_survive_list_edit_and_index(make_app, storage):
    components = {"storage": {storage: {"backend": storage}}, "file_system": {"default": {"storage": storage}}}
    path = "remefs://project/meeting.md"
    header = (
        "name: on\ndescription: 12:30\nmemory_tags: [yes, off, 12:30]\n"
        "schedule: {on: 09:30, off: 17:00, day: 2026-01-02}\n"
        'values: [true, false, null, 010, 0o10, 0x10, 1e3, -2.5, "1e3"]'
    )
    expected = {
        "name": "on",
        "description": "12:30",
        "memory_tags": ["yes", "off", "12:30"],
        "schedule": {"on": "09:30", "off": "17:00", "day": "2026-01-02"},
        "values": [True, False, None, 10, 8, 16, 1000.0, -2.5, "1e3"],
    }
    async with make_app(components=components) as app:
        note = f"---\n{header}\n---\nMeeting\n"
        assert (await app.run_job("shell", cmd=f"printf '%s' '{note}' > {path}")).success

        async def check_fields():
            result = await app.run_job("list_frontmatter", path=path)
            assert result.success, result.answer
            assert result.answer["items"][0]["frontmatter"] == expected
            assert (await app.run_job("reconcile_indexes")).success
            graph = app.context.components["file_graph"]["default"]
            (node,) = await graph.get_nodes(["project/meeting.md"])
            assert node.front_matter.model_dump() == expected
            tags = app.context.components["tag_index"]["default"]
            assert await tags.tags_for_path("project/meeting.md") == expected["memory_tags"]

        await check_fields()
        expected["labels"] = ["true", "null", "08", "0o10", "1e3"]
        update = await app.run_job("update_frontmatter", path=path, key="labels", value=expected["labels"])
        assert update.success, update.answer
        await check_fields()
        assert (await app.run_job("shell", cmd=f"cat {path}")).answer.endswith("---\nMeeting\n")


@pytest.mark.asyncio
@pytest.mark.parametrize("storage", ["local", "sqlite"])
async def test_frontmatter_preserves_next_line_in_keys_and_values(make_app, storage):
    components = {"storage": {storage: {"backend": storage}}, "file_system": {"default": {"storage": storage}}}
    path = "remefs://project/fields.md"
    note = '---\n"chosen\\Ntime": morning\n"chosen time": afternoon\n---\nBody\n'
    async with make_app(components=components) as app:
        assert (await app.run_job("shell", cmd=f"printf '%s' '{note}' > {path}")).success
        assert (await app.run_job("update_frontmatter", path=path, key="reviewed", value=True)).success
        result = await app.run_job("list_frontmatter", path=path)
        assert result.answer["items"][0]["frontmatter"] == {
            "chosen\x85time": "morning",
            "chosen time": "afternoon",
            "reviewed": True,
        }
        for value in ("a\x85b", "a\r\nb\u2028c\u2029d"):
            field = dict(path=path, key="description", value=value)
            first = await app.run_job("update_frontmatter", **field)
            retry = await app.run_job("update_frontmatter", **field)
            assert first.success and first.answer["changed"]
            assert retry.success and retry.answer == {**first.answer, "changed": False}
        assert (await app.run_job("shell", cmd=f"cat {path}")).answer.endswith("---\nBody\n")


@pytest.mark.asyncio
async def test_frontmatter_writes_custom_json_values(make_app):
    async with make_app() as app:
        path = "remefs://project/note.md"
        assert (await app.run_job("shell", cmd=f"echo hello > {path}")).success

        async def write(key, value):
            result = await app.run_job("update_frontmatter", path=path, key=key, value=value)
            assert result.success, result.answer
            return result.answer

        first = await write("my.key", None)
        assert first["changed"]
        assert await write("my.key", None) == {**first, "changed": False}
        await write("memory_tags", ["Keep Case", "Keep Case", 42, "42", "keep_case"])
        await write("other", '["text"]')
        await write("my.key", {"items": [1], "extra": 2})
        assert (await write("my.key", {"items": [1]}))["changed"]
        assert (await write("my.key", {"items": [True]}))["changed"]
        saved = (await app.run_job("shell", cmd=f"cat {path}")).answer
        _, header, body = saved.split("---\n")
        assert body == "hello\n"
        fields = yaml.safe_load(header)
        assert fields["my.key"]["items"][0] is True and "extra" not in fields["my.key"]
        assert fields["other"] == '["text"]'
        assert fields["memory_tags"] == ["Keep Case", 42]
        await write("name", 42)
        await write("description", None)
        result = await app.run_job("list_frontmatter", path=path)
        assert result.answer["items"][0]["frontmatter"] == {**fields, "name": 42, "description": None}
        assert not (await app.run_job("update_frontmatter", path="remefs://project", key="name", value=0)).success
        assert not (await app.run_job("update_frontmatter", path=path, key=" ", value=0)).success


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["memory_tags", "topics"])
async def test_frontmatter_rejects_unsearchable_tag_values_before_writing(make_app, key):
    async with make_app(components={"tag_index": {"default": {"tag_key": key}}}) as app:
        path = "remefs://project/note.md"
        assert (await app.run_job("shell", cmd=f"echo hello > {path}")).success
        for value in ('["retry"]', "retry", None, [True], ["retry", {}], [" "]):
            result = await app.run_job("update_frontmatter", path=path, key=key, value=value)
            assert not result.success and result.metadata["file_system"]["error"]["code"] == "invalid_tags"
            assert ("searchable tag" if isinstance(value, list) else '"value":[') in result.answer
        assert (await app.run_job("shell", cmd=f"cat {path}")).answer == "hello\n"
        for tags in (["Retry", 42], []):
            assert (await app.run_job("update_frontmatter", path=path, key=key, value=tags)).success
            assert (await app.run_job("reconcile_indexes")).success
            match = await app.run_job("search", path=path, tags=["retry", "42"], tag_match="all")
            assert match.success and match.answer["total_files"] == int(bool(tags))


@pytest.mark.asyncio
@pytest.mark.parametrize("storage", ["local", "sqlite"])
@pytest.mark.parametrize("key,limit", [("memory_tags", 20), ("topics", 2)])
async def test_frontmatter_counts_distinct_indexed_tags_before_writing(make_app, storage, key, limit):
    components = {"storage": {storage: {"backend": storage}}, "file_system": {"default": {"storage": storage}}}
    if key == "topics":
        components["tag_index"] = {"default": {"tag_key": key, "max_tags_per_file": limit}}
    path = "remefs://project/note.md"
    expected = [f"Topic {i}" for i in range(limit)]
    tags = [*expected, "TOPIC_0", "  topic   0 "]
    async with make_app(components=components) as app:
        assert (await app.run_job("shell", cmd=f"echo hello > {path}")).success
        saved = await app.run_job("update_frontmatter", path=path, key=key, value=tags)
        assert saved.success, saved.answer
        before = (await app.run_job("shell", cmd=f"cat {path}")).answer
        assert yaml.safe_load(before.split("---\n")[1])[key] == expected
        assert (await app.run_job("reconcile_indexes")).success
        match = await app.run_job("search", path=path, tags=tags, tag_match="all")
        assert match.success and match.answer["total_files"] == 1

        rejected = await app.run_job("update_frontmatter", path=path, key=key, value=[*tags, "extra"])
        assert not rejected.success and rejected.metadata["file_system"]["error"]["code"] == "invalid_tags"
        assert f"at most {limit} distinct tags" in rejected.answer
        assert (await app.run_job("shell", cmd=f"cat {path}")).answer == before
        retry = await app.run_job(
            "update_frontmatter", path=path, key=key, value=tags, expected_version=saved.answer["version"]
        )
        assert retry.success and not retry.answer["changed"]


@pytest.mark.asyncio
async def test_frontmatter_rejects_stale_edits(make_app):
    async with make_app() as app:
        path = "remefs://project/note.md"
        assert (await app.run_job("shell", cmd=f"echo hello > {path}")).success
        field = dict(path=path, key="description")
        first = await app.run_job("update_frontmatter", **field, value="first")
        assert first.success
        version = first.answer["version"]
        second = await app.run_job("update_frontmatter", **field, value="second", expected_version=version)
        assert second.success and second.answer["changed"]
        stale = await app.run_job("update_frontmatter", **field, value="stale", expected_version=version)
        assert not stale.success and "version changed" in stale.answer
        assert "description: second" in (await app.run_job("shell", cmd=f"cat {path}")).answer


@pytest.mark.asyncio
async def test_frontmatter_retry_preserves_shell_edit_after_rebuild(make_app):
    async with make_app() as app:
        path = "remefs://project/note.md"
        note = "---\ndescription: Meeting\nmemory_tags: [draft]\n---\nMonday\n"
        assert (await app.run_job("shell", cmd=f"printf '%s' '{note}' > {path}")).success
        code = f"""import json
p = {path!r}
print(json.loads(reme.stat(p))["version"])
print(reme.cat(p), end="")"""
        snapshot = await app.run_job("python", code=code)
        assert snapshot.success
        version, contents = snapshot.answer.split("\n", 1)
        assert contents == note

        assert (await app.run_job("shell", cmd=f"echo rescheduled >> {path}")).success
        edit = dict(path=path, key="memory_tags", value=["confirmed"])
        stale = await app.run_job("update_frontmatter", **edit, expected_version=version)
        assert not stale.success
        error = stale.metadata["file_system"]["error"]
        assert error["code"] == "file_conflict"
        assert (await app.run_job("shell", cmd=f"cat {path}")).answer == note + "rescheduled\n"
        assert error["details"]["expected_version"] == version
        current = error["details"]["current_version"]
        assert current and current != version

        retry = await app.run_job("update_frontmatter", **edit, expected_version=current)
        assert retry.success and retry.answer["changed"]
        for name in ("keyword_index", "tag_index"):
            await app.context.components[name]["default"].rebuild()
        saved = (await app.run_job("shell", cmd=f"cat {path}")).answer
        assert "description: Meeting" in saved and saved.endswith("---\nMonday\nrescheduled\n")
        match = await app.run_job("search", query="rescheduled", tags=["confirmed"])
        assert match.success and path in match.answer and "rescheduled" in match.answer
        previous = await app.run_job("search", tags=["draft"])
        assert previous.success and not previous.answer["items"]


@pytest.mark.asyncio
async def test_patch_preserves_new_tags_and_rejects_stale_context(make_app):
    async with make_app() as app:
        path = "remefs://project/note.md"
        assert (await app.run_job("shell", cmd=f"echo original > {path}")).success
        patch = "*** Begin Patch\n*** Update File: remefs://project/note.md\n@@\n-original\n+edited\n*** End Patch"
        assert (await app.run_job("update_frontmatter", path=path, key="memory_tags", value=["meeting"])).success
        assert (await app.run_job("apply_patch", patch=patch)).success
        stale = await app.run_job("apply_patch", patch=patch)
        assert not stale.success and stale.metadata["file_system"]["error"]["code"] == "invalid_patch"
        saved = (await app.run_job("shell", cmd=f"cat {path}")).answer
        assert "meeting" in saved and saved.endswith("---\nedited\n")


@pytest.mark.asyncio
@pytest.mark.parametrize("job", ["update_frontmatter", "apply_patch"])
async def test_edit_rejects_external_write_between_read_and_commit(make_app, monkeypatch, tmp_path, job):
    async with make_app() as app:
        path = "remefs://project/note.md"
        assert (await app.run_job("shell", cmd=f"echo original > {path}")).success
        read_blob = ScopedFileOps.read_blob

        async def read_then_append(self, raw, **kwargs):
            blob = await read_blob(self, raw, **kwargs)
            with (tmp_path / "workspace/project/note.md").open("ab") as note:
                note.write(b"concurrent\n")
            return blob

        with monkeypatch.context() as patch:
            patch.setattr(ScopedFileOps, "read_blob", read_then_append)
            if job == "apply_patch":
                change = (
                    "*** Begin Patch\n*** Update File: remefs://project/note.md\n@@\n-original\n+edited\n*** End Patch"
                )
                result = await app.run_job(job, patch=change)
            else:
                result = await app.run_job(job, path=path, key="description", value="edited")
        assert not result.success and result.metadata["file_system"]["error"]["code"] == "file_conflict"
        assert (await app.run_job("shell", cmd=f"cat {path}")).answer == "original\nconcurrent\n"


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["create", "append", "move", "move_directory"])
async def test_local_post_commit_error_reports_changes_once(make_app, tmp_path, monkeypatch, operation):
    async with make_app() as app:
        fs = app.context.components["file_system"]["default"]
        project = tmp_path / "workspace/project"
        source, target = "remefs://project/src", "remefs://project/dst"
        if operation == "move_directory":
            (project / "src").mkdir()
        elif operation == "move":
            (project / "src").write_bytes(b"X")
        elif operation == "append":
            (project / "dst").write_bytes(b"old")
        moved = operation.startswith("move")
        cmd = f"mv {source} {target}" if moved else f"printf X {'>>' if operation == 'append' else '>'} {target}"
        events = []
        stop = fs.subscribe(kinds={"content", "move"}, source_dirs=["remefs://project"], enqueue=events.append)
        stat_sync = fs.storage._stat_sync

        def fail_after_commit(path):
            dst = project / "dst"
            if path.parts == ("project", "dst") and dst.exists() and (dst.is_dir() or dst.read_bytes().endswith(b"X")):
                raise FileSystemError("io_error", "cannot read committed version")
            return stat_sync(path)

        monkeypatch.setattr(fs.storage, "_stat_sync", fail_after_commit)
        result = await app.run_job("shell", cmd=cmd)
        stop()
        meta = result.metadata["reme_shell"]
        assert not result.success and meta["error"]["code"] == "io_error"
        assert meta["changed_paths"] == ([source, target] if moved else [target])
        (event,) = events
        assert list(map(str, event.paths)) == meta["changed_paths"]
        assert event.kind == ("move" if moved else "content")
        assert event.subtree == (operation == "move_directory")
        if operation == "append":
            assert (project / "dst").read_bytes() == b"oldX"


@pytest.mark.asyncio
async def test_upload_cancellation_keeps_the_completed_write(make_app, monkeypatch):
    async with make_app() as app:
        storage = app.context.components["storage"]["local"]
        write = storage.write_bytes
        channel = {"data": BytesIO(b"new-value"), "media": FILE}

        async def cancel_after_write(*args, **kwargs):
            receipt = await write(*args, **kwargs)
            # Cancel the waiting transfer before it can receive the worker's result.
            transfer.cancel()
            return receipt

        monkeypatch.setattr(storage, "write_bytes", cancel_after_write)
        transfer = asyncio.create_task(
            run_transfer(app.context.jobs["upload"], channel, remefs_path="remefs://project/note")
        )
        with pytest.raises(asyncio.CancelledError):
            await transfer
        assert channel["progress"]["files_copied"] == 1
        assert channel["progress"]["bytes_copied"] == 9


@pytest.mark.asyncio
@pytest.mark.parametrize("committed", [False, True])
async def test_upload_progress_counts_only_committed_entries(make_app, tmp_path, monkeypatch, committed):
    async with make_app() as app:
        storage = app.context.components["storage"]["local"]
        project = tmp_path / "workspace/project"
        (project / "same").write_bytes(b"same")
        data = BytesIO()
        with zipfile.ZipFile(data, "w") as archive:
            archive.writestr("same", b"same")
            archive.writestr("dir/first", b"abc")
            archive.writestr("dir/second", b"new-value")
            archive.writestr("dir/last", b"untouched")
        write = storage.write_bytes
        stat_sync = storage._stat_sync

        async def write_entry(path, *args, **kwargs):
            if not committed and path.parts[-1] == "second":
                raise FileSystemError("timeout", "before publish")
            return await write(path, *args, **kwargs)

        def stat_entry(path):
            if path.parts[-1:] == ("second",) and (project / "dir/second").exists():
                raise FileSystemError("io_error", "after publish")
            return stat_sync(path)

        monkeypatch.setattr(storage, "write_bytes", write_entry)
        monkeypatch.setattr(storage, "_stat_sync", stat_entry)
        channel = {"data": data, "media": DIRECTORY}
        result = await run_transfer(app.context.jobs["upload"], channel, remefs_path="remefs://project")
        assert not result.success
        progress = result.metadata["transfer"]
        assert progress["files_skipped"] == progress["dirs_created"] == 1
        assert progress["files_copied"] == (2 if committed else 1)
        assert progress["bytes_copied"] == (12 if committed else 3)
        assert progress["path"] == "remefs://project/dir/second"
        assert (project / "dir/second").exists() == committed
        assert not (project / "dir/last").exists()


@pytest.mark.asyncio
@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
@pytest.mark.parametrize("mode", [0o600, 0o640, 0o700, 0o755])
async def test_local_edits_keep_file_permissions(make_app, tmp_path, mode):
    async with make_app() as app:
        path = "remefs://project/note.md"
        note = tmp_path / "workspace/project/note.md"
        assert (await app.run_job("shell", cmd=f"echo old > {path}")).success
        assert stat.S_IMODE(note.stat().st_mode) == 0o600
        note.chmod(mode)
        patch = f"*** Begin Patch\n*** Update File: {path}\n@@\n-old\n+edited\n*** End Patch"
        assert (await app.run_job("apply_patch", patch=patch)).success
        assert stat.S_IMODE(note.stat().st_mode) == mode
        assert (await app.run_job("update_frontmatter", path=path, key="title", value="Note")).success
        assert stat.S_IMODE(note.stat().st_mode) == mode
        assert (await app.run_job("shell", cmd=f"echo added >> {path}")).success
        assert note.read_bytes().endswith(b"edited\nadded\n")
        assert stat.S_IMODE(note.stat().st_mode) == mode


@pytest.mark.asyncio
@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
async def test_local_permissions_restored_only_after_publication(make_app, tmp_path, monkeypatch):
    async with make_app() as app:
        path = "remefs://project/note.md"
        note = tmp_path / "workspace/project/note.md"
        note.write_bytes(b"original\n")
        note.chmod(0o640)

        def deny_restore(fd, mode):
            assert os.path.samestat(os.fstat(fd), note.stat())
            assert stat.S_IMODE(note.stat().st_mode) == 0o600 and mode == 0o640
            raise PermissionError("cannot restore permissions")

        monkeypatch.setattr(os, "fchmod", deny_restore)
        result = await app.run_job("shell", cmd=f"echo added >> {path}")
        assert not result.success and result.metadata["reme_shell"]["changed_paths"] == [path]
        assert note.read_bytes() == b"original\nadded\n"
        assert not list(note.parent.glob(".reme-*"))


@pytest.mark.asyncio
@pytest.mark.skipif(os.name == "nt", reason="Windows pins the open directory against moves")
@pytest.mark.parametrize(("child", "recreate"), [("", True), ("", False), ("/nested", True)])
async def test_local_write_rejects_moved_parent(make_app, tmp_path, monkeypatch, child, recreate):
    async with make_app() as app:
        root = "remefs://project"
        source, target = f"{root}/drafts{child}", f"{root}/published{child}"
        assert (await app.run_job("shell", cmd=f"mkdir -p {source}; echo original > {source}/note.md")).success
        storage = app.context.components["storage"]["local"]
        io = storage._io
        staged, resume = asyncio.Event(), asyncio.Event()

        async def pause_after_sync(function, *args):
            result = await io(function, *args)
            if function is os.fsync and not staged.is_set():
                staged.set()
                await resume.wait()
            return result

        monkeypatch.setattr(storage, "_io", pause_after_sync)
        early = asyncio.create_task(app.run_job("shell", cmd=f"echo draft > {source}/note.md"))
        try:
            async with asyncio.timeout(10):
                await staged.wait()
                assert (await app.run_job("shell", cmd=f"mv {root}/drafts {root}/published")).success
                assert (await app.run_job("shell", cmd=f"echo final > {target}/note.md")).success
                if recreate:
                    assert (await app.run_job("shell", cmd=f"mkdir -p {source}")).success
        finally:
            resume.set()
            result = await early

        data = result.metadata["reme_shell"]
        assert not result.success and data["error"]["code"] == "file_conflict", data
        assert not data["changed_paths"]
        project = tmp_path / "workspace/project"
        assert (project / f"published{child}/note.md").read_bytes() == b"final\n"
        assert not (project / f"drafts{child}/note.md").exists()
        assert not list(project.rglob(".reme-*"))


@pytest.mark.parametrize(
    "key,path", [("project_dir", ".reme.lock"), ("agent_dir", ".REME.LOCK/sessions"), ("storage_dir", ".reme.lock/db")]
)
def test_workspace_lock_cannot_be_a_directory(make_app, key, path):
    with pytest.raises(ValueError, match="workspace lock"):
        make_app(**{key: path})
    assert getattr(make_app(**{key: "notes/.reme.lock"}).config, key) == "notes/.reme.lock"


def test_local_storage_rejects_client_disk_setting(make_app):
    with pytest.raises(ValueError, match="_client_disk"):
        make_app(components={"storage": {"local": {"backend": "local", "_client_disk": True}}})


@pytest.mark.asyncio
@pytest.mark.parametrize("write", [False, True])
async def test_client_disk_scope_only_covers_selected_tree(tmp_path, write):
    async with local_files(tmp_path / "disk/selected", write=write) as (files, root):
        assert files.scope.allows(root.child("note.md"))
        assert files.scope.allows(root, write=True) is write
        assert files.scope.allows(root.parent, write=True) is write
        sibling = root.parent.child("other")
        assert not files.scope.allows(sibling)
        assert not files.scope.allows(sibling, write=True)


@pytest.mark.asyncio
async def test_client_disk_transfer_round_trip(make_app, tmp_path):
    disk = tmp_path / "disk"
    disk.mkdir()
    source = disk / "note.md"
    source.write_bytes(b"evidence")
    target = disk / "copies/note.md"
    async with make_app() as app:
        for name, path in (("upload", source), ("download", target)):
            tool = TransferTool(name, disk, job=app.context.jobs[name])
            result = await tool(local_path=str(path), remefs_path="remefs://project/note.md")
            assert result.success, result.answer
    assert target.read_bytes() == source.read_bytes()


def test_local_storage_cannot_mount_the_workspace_lock():
    from reme.schema.storage_config import LocalStorageConfig

    with pytest.raises(ValueError, match="workspace lock"):
        LocalStorageConfig(path=".reme.lock/mount")
    assert LocalStorageConfig(path=".").path == "."


@pytest.mark.parametrize("path", ["bad\nname", "bad\0name", "dir\\child", "dir//child", "dir/../child", "dir/"])
def test_directory_errors_identify_the_config_field(path):
    from pydantic import ValidationError

    from reme.schema.application_config import ApplicationConfig
    from reme.schema.storage_config import LocalStorageConfig, SSHStorageConfig

    for model, field, settings in (
        (ApplicationConfig, "agent_dir", {"agent_dir": path}),
        (LocalStorageConfig, "path", {"path": path}),
        (SSHStorageConfig, "path", {"host": "example", "path": "/" + path}),
    ):
        with pytest.raises(ValidationError) as invalid:
            model(**settings)
        assert invalid.value.errors()[0]["loc"] == (field,)


def test_workspace_scopes_reject_equivalent_directory_spellings(make_app):
    with pytest.raises(ValueError, match="project_dir overlaps"):
        make_app(agent_dir="Privé/sessions", project_dir="PRIVE\u0301")


@pytest.mark.asyncio
@pytest.mark.parametrize("storage_workspace", ["local", "sftp"], indirect=True)
async def test_storage_protects_private_paths_and_their_ancestors(storage_workspace):
    start, _ = storage_workspace
    async with start(agent_dir="Privé/sessions", storage_dir="Privé/data") as app:
        storage = app.context.components["file_system"]["default"].storage
        parent = BackendPath(("PRIVE\u0301",))
        for path in (parent.child("sessions"), parent.child("data").child("db"), BackendPath((".REME.LOCK",))):
            with pytest.raises(FileSystemError) as denied:
                await storage.stat(path)
            assert denied.value.code == "permission_denied"
        with pytest.raises(FileSystemError) as denied:
            await storage.rename(parent, BackendPath(("moved",)))
        assert denied.value.code == "permission_denied"


@pytest.mark.asyncio
async def test_workspace_lock_released_on_close(make_app):
    async with make_app():
        with pytest.raises(RuntimeError, match="already in use"):
            await make_app().start()
    async with make_app() as reopened:
        assert reopened.is_started


@pytest.mark.asyncio
async def test_python_reads_shell_output_without_a_model(make_app):
    async with make_app() as app:
        assert "agent_wrapper" not in app.context.components
        assert (await app.run_job("shell", cmd="mkdir -p remefs://project/mailer")).success
        assert (await app.run_job("shell", cmd="echo hello > remefs://project/mailer/a.md")).success
        result = await app.run_job("python", code="print(reme.cat('remefs://project/mailer/a.md'), end='')")
        assert result.success and result.answer == "hello\n"
        matches = await app.run_job(
            "python",
            code="print(reme.rg('-n', '-g', '*.md', 'hello', 'remefs://project/mailer'), end='')",
        )
        assert matches.success and matches.answer == "remefs://project/mailer/a.md:1:hello\n"


@pytest.mark.asyncio
@pytest.mark.parametrize("preset", ["file_system", "default"])
async def test_project_notes_and_workspace_boundaries(make_app, tmp_path, preset):
    workspace = tmp_path / "workspace"
    async with make_app(preset, project_dir="notes/projects") as app:
        roots = {"notes/projects", "session", "global", "plugin"}
        for root in roots | {"resource"}:
            assert (workspace / root).is_dir()
        for root in ("daily", "digest", "project"):
            assert not (workspace / root).exists()
        for name in ("keyword_index", "tag_index", "file_graph", "context_index"):
            index = app.context.components[name]["default"]
            assert {path.relative for path in index.source_dirs} == roots
        for root in roots | {"resource"}:
            path = f"remefs://{root}/note.md"
            assert (await app.run_job("shell", cmd=f"echo evidence > {path}")).success
            code = f"reme.tee('{path}', stdin='updated')"
            assert (await app.run_job("python", code=code)).success
            patch = f"*** Begin Patch\n*** Update File: {path}\n@@\n-updated\n+verified\n*** End Patch"
            assert (await app.run_job("apply_patch", patch=patch)).success
            assert (await app.run_job("update_frontmatter", path=path, key="description", value="ok")).success
            assert "verified" in (workspace / root / "note.md").read_text()
        for root in ("notes", "project", "daily", "digest", "indexes", "reme_agents"):
            result = await app.run_job("shell", cmd=f"echo forbidden > remefs://{root}/note.md")
            assert not result.success
            assert not (workspace / root / "note.md").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("preset", ["file_system", "default"])
async def test_resource_transfer_and_preview_follow_configured_roots(make_app, preset):
    png = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAMAAAACCAIAAAASFvFNAAAAEElEQVR4nGMQaPgHQQxwFgBXyAlV9mmW3QAAAABJRU5ErkJggg=="
    )
    async with make_app(preset, resource_dir="assets") as app:
        jobs = app.context.jobs
        for root in ["assets", "project", "global", "session", "plugin"]:
            path = f"remefs://{root}/image.png"
            channel = {"data": BytesIO(png), "media": FILE}
            assert (await run_transfer(jobs["upload"], channel, remefs_path=path)).success
            assert (await app.run_job("view_image", path=path)).success
            output = BytesIO()
            assert (await run_transfer(jobs["download"], {"data": output}, remefs_path=path)).success
            assert output.getvalue() == png
        assert not (await app.run_job("shell", cmd="cat remefs://assets/image.png", _allowed_paths=["project"])).success
        code = "print(reme.touch('remefs://assets/x').error['code'])"
        denied = await app.run_job("python", code=code, _allowed_paths=["project"])
        assert denied.success and denied.answer.strip() == "permission_denied"


@pytest.mark.asyncio
async def test_index_uris_round_trip_through_file_tools(make_app):
    note = "remefs://project/a%20b.md"
    literal = "remefs://project/a%2520b.md"
    async with make_app() as app:
        patch = (
            f"*** Begin Patch\n*** Add File: {note}\n+unchanged\n"
            f"*** Add File: {literal}\n+evidence\n+[link](a%20b.md#section)\n*** End Patch"
        )
        assert (await app.run_job("apply_patch", patch=patch)).success
        assert (await app.run_job("update_frontmatter", path=literal, key="memory_tags", value=["test"])).success
        tags = await app.run_job("list_tags", path=literal)
        assert tags.answer["items"] == [("test", 1)]
        tagged = await app.run_job("search", tags=["test"], path="remefs://project")
        path = tagged.answer["items"][0]["path"]
        assert path == literal
        hits = await app.run_job("search", query="evidence", tags=["test"], path=path)
        assert hits.metadata["results"][0]["path"] == path
        result = await app.run_job("traverse", path=[path, path], direction="forward")
        graph = result.metadata["graph"]
        assert graph["version"] == 2 and graph["seeds"] == [literal]
        assert [(n["id"], n["path"]) for n in graph["nodes"]] == [(literal, literal), (note, note)]
        assert graph["edges"] == [{"source": literal, "target": note, "target_anchor": "section", "depth": 1}]
        assert f"{literal} -> {note} (depth=1, anchor=section)" in result.answer
        source = graph["edges"][0]["source"]
        patch = f"*** Begin Patch\n*** Update File: {source}\n@@\n-evidence\n+verified\n*** End Patch"
        updated = await app.run_job("apply_patch", patch=patch)
        assert updated.answer["changed_paths"] == [literal]
        assert "verified" in (await app.run_job("shell", cmd=f"cat {literal}")).answer
        assert (await app.run_job("shell", cmd=f"cat {note}")).answer == "unchanged\n"


@pytest.mark.asyncio
async def test_patch_move_and_delete_use_uris(make_app):
    source = "remefs://project/start.md"
    target = "remefs://project/%E4%B8%AD%20%23%25.md"
    async with make_app() as app:
        assert (await app.run_job("shell", cmd=f"echo old > {source}")).success
        patch = f"*** Begin Patch\n*** Update File: {source}\n*** Move to: {target}\n@@\n-old\n+new\n*** End Patch"
        moved = await app.run_job("apply_patch", patch=patch)
        assert moved.success, moved.answer
        assert (await app.run_job("shell", cmd=f"cat {target}")).answer == "new\n"
        assert not (await app.run_job("shell", cmd=f"test -e {source}")).success
        deleted = await app.run_job("apply_patch", patch=f"*** Begin Patch\n*** Delete File: {target}\n*** End Patch")
        assert deleted.answer["changed_paths"] == [target]


@pytest.mark.asyncio
async def test_patch_rejects_directory_uris_before_writing(make_app):
    source = "remefs://project/source.md"
    target = "remefs://project/target.md"
    async with make_app() as app:
        assert (await app.run_job("shell", cmd=f"echo original > {source}")).success
        for edit in [
            f"*** Delete File: {source}/",
            f"*** Update File: {source}\n*** Move to: {target}/\n@@\n-original\n+new",
        ]:
            patch = f"*** Begin Patch\n*** Add File: {target}\n+first\n{edit}\n*** End Patch"
            result = await app.run_job("apply_patch", patch=patch)
            assert not result.success
            assert (await app.run_job("shell", cmd=f"cat {source}")).answer == "original\n"
            assert not (await app.run_job("shell", cmd=f"test -e {target}")).success


@pytest.mark.asyncio
async def test_tools_reject_relative_paths_before_mutation(make_app):
    async with make_app() as app:
        uri = "remefs://project/note.md"
        relative = "project/note.md"
        for job, args in [
            ("search", dict(query="note", path=relative)),
            ("list_tags", dict(path=relative)),
            ("traverse", dict(path=relative)),
            ("traverse", dict(path=[uri, relative])),
        ]:
            assert not (await app.run_job(job, **args)).success
        for edit in [
            f"*** Add File: {relative}\n+bad",
            f"*** Delete File: {relative}",
            f"*** Update File: {uri}\n*** Move to: {relative}\n@@\n-old\n+new",
            "*** Add File: remefs://project/%2e%2e/escape.md\n+bad",
        ]:
            patch = f"*** Begin Patch\n*** Add File: {uri}\n+old\n{edit}\n*** End Patch"
            result = await app.run_job("apply_patch", patch=patch)
            assert result.metadata["file_system"]["error"]["code"] == "invalid_path"
            assert not (await app.run_job("shell", cmd=f"test -e {uri}")).success


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("other", "matches_all"),
    [("x" * 65, False), ("💡", False), ("   ", False), (" MAIL ", True)],
)
async def test_search_tag_matching_after_normalization(make_app, tmp_path, other, matches_all):
    note = tmp_path / "workspace/project/mail.md"
    note.parent.mkdir(parents=True)
    note.write_text("---\nmemory_tags: [mail]\n---\nquasar\n")
    async with make_app() as app:
        tags = ["mail", other]
        for mode in ("all", "any"):
            expected = ["remefs://project/mail.md"] if mode == "any" or matches_all else []
            listed = await app.run_job("search", tags=tags, tag_match=mode)
            assert listed.success and [item["path"] for item in listed.answer["items"]] == expected
            hits = await app.run_job("search", query="quasar", tags=tags, tag_match=mode)
            assert hits.success and [hit["path"] for hit in hits.metadata["results"]] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["all", "any"])
async def test_keyword_search_distinguishes_empty_and_blank_tags(make_app, mode):
    async with make_app() as app:
        path = "remefs://project/mail.md"
        assert (await app.run_job("shell", cmd=f"echo quasar > {path}")).success
        for tags, expected in [([], [path]), (["   "], [])]:
            result = await app.run_job("search", query="quasar", tags=tags, tag_match=mode)
            assert result.success
            assert [hit["path"] for hit in result.metadata["results"]] == expected


@pytest.mark.asyncio
async def test_search_after_restart(make_app):
    async with make_app() as app:
        cmd = "printf '%s' '---\nmemory_tags: [Live]\n---\ntoday' > remefs://project/live.md"
        assert (await app.run_job("shell", cmd=cmd)).success
    async with make_app() as app:
        await app.context.components["tag_index"]["default"].refresh()
        result = await app.run_job("search", tags=["Live"])
        assert [item["path"] for item in result.answer["items"]] == ["remefs://project/live.md"]


def http_service(app):
    service = create_service(app, api_token="")
    service.build_service(app)
    service.add_jobs(app)
    return service


@pytest.mark.asyncio
async def test_search_tag_limits_and_read_scope(make_app, tmp_path):
    for directory in ("team", "other"):
        note = tmp_path / "workspace/project" / directory / "mail.md"
        note.parent.mkdir(parents=True)
        note.write_text("---\nmemory_tags: [mail, retry, later]\n---\nquasar\n")
    visible = ["remefs://project/team/mail.md"]
    scope = {"_allowed_paths": ["project/team"]}
    cases = [
        ("all", ["mail", "retry"], visible),
        ("all", ["mail", "retryx"], []),
        ("all", ["mail", "retry", "later"], []),
        ("any", ["other", "later", "mail"], visible),
    ]
    async with make_app(
        components={"tag_index": {"default": {"max_tag_length": 5, "max_tags_per_file": 2}}},
        service={"injected_job_kwargs": scope},
    ) as app:
        async with Client(http_service(app).mcp_server) as mcp:
            counts = await mcp.call_tool("reme_list_tags", {})
            assert counts.structured_content["items"] == [["mail", 1], ["retry", 1]]
            hidden = await mcp.call_tool("reme_list_tags", {"path": "remefs://project/other"})
            assert hidden.structured_content["total_tags"] == 0
            for mode, tags, expected in cases:
                filters = {"tags": tags, "tag_match": mode}
                listed = await mcp.call_tool("reme_search", filters)
                assert [item["path"] for item in listed.structured_content["items"]] == expected
                hits = await app.run_job("search", query="quasar", **filters, **scope)
                assert hits.success and [hit["path"] for hit in hits.metadata["results"]] == expected


@pytest.mark.asyncio
async def test_mcp_list_frontmatter_returns_readable_scoped_paths(make_app, tmp_path, monkeypatch):
    from fastmcp.exceptions import ToolError

    directory = tmp_path / "workspace/project/team"
    directory.mkdir(parents=True)
    (directory / "a b.md").write_text("---\nname: Visible\n---\nReadable body\n")
    (directory / "private.md").write_text("---\nname: Private\n---\nSecret body\n")
    async with make_app(service={"injected_job_kwargs": {"_allowed_paths": ["project/team/a b.md"]}}) as app:
        reconcile = AsyncMock(side_effect=RuntimeError("index unavailable"))
        monkeypatch.setattr(app.context.components["tag_index"]["default"], "reconcile", reconcile)
        monkeypatch.setattr(app.context.components["keyword_index"]["default"], "reconcile", reconcile)
        service = http_service(app)
        async with Client(service.mcp_server) as mcp:
            result = await mcp.call_tool("reme_list_frontmatter", {"path": "remefs://project/team"})
            items = json.loads(result.content[0].text)["items"]
            assert items == [
                {"filename": "a b.md", "path": "remefs://project/team/a%20b.md", "frontmatter": {"name": "Visible"}}
            ]
            result = await mcp.call_tool("reme_shell", {"cmd": f"cat '{items[0]['path']}'"})
            assert result.content[0].text == "---\nname: Visible\n---\nReadable body\n"
            with pytest.raises(ToolError):
                await mcp.call_tool("reme_list_frontmatter", {"path": "remefs://project/team/private.md"})
            with pytest.raises(ToolError):
                await mcp.call_tool("reme_shell", {"cmd": "cat remefs://project/team/private.md"})
        reconcile.assert_not_awaited()


@pytest.mark.asyncio
async def test_mcp_search_result_can_be_read_without_metadata_lookup(make_app, tmp_path):
    directory = tmp_path / "workspace/project/team"
    directory.mkdir(parents=True)
    (directory / "a b.md").write_text("A distinctive quokka rehearsal note.\n")
    (directory / "private.md").write_text("A private quokka rehearsal note.\n")
    async with make_app("default", service={"injected_job_kwargs": {"_allowed_paths": ["project/team/a b.md"]}}) as app:
        service = http_service(app)
        async with Client(service.mcp_server) as mcp:
            result = await mcp.call_tool("reme_search", {"query": "quokka", "path": "remefs://project/team"})
            answer = result.content[0].text
            assert "private.md" not in answer
            path = answer.splitlines()[0]
            assert path == "remefs://project/team/a%20b.md"
            result = await mcp.call_tool("reme_python", {"code": f"print(reme.cat({path!r}), end='')"})
            assert result.content[0].text == "A distinctive quokka rehearsal note.\n"


@pytest.mark.asyncio
async def test_http_and_mcp_share_workspace(make_app):
    async with make_app() as app:
        service = http_service(app)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=service.api), base_url="http://127.0.0.1"
        ) as http:
            patch = "*** Begin Patch\n*** Add File: remefs://project/a.md\n+hello\n*** End Patch"
            assert (await http.post("/apply_patch", json={"patch": patch})).json()["success"]
            code = "print(reme.grep('-n', 'hello', 'remefs://project/a.md'), end='')"
            response = await http.post("/python", json={"code": code})
            assert response.json()["answer"] == "1:hello\n"
        async with Client(service.mcp_server) as mcp:
            result = await mcp.call_tool("reme_python", {"code": code})
            assert result.content[0].text == "1:hello\n"
            result = await mcp.call_tool("reme_shell", {"cmd": "cat remefs://project/a.md"})
            assert result.content[0].text == "hello\n"
            result = await mcp.call_tool("reme_list_frontmatter", {"path": "remefs://project/a.md"})
            assert json.loads(result.content[0].text) == {
                "items": [{"filename": "a.md", "path": "remefs://project/a.md", "frontmatter": {}}]
            }


@pytest.mark.asyncio
async def test_service_and_job_permissions_intersect(make_app, tmp_path):
    (tmp_path / "workspace/project/team/shared").mkdir(parents=True)
    async with make_app(
        jobs={"apply_patch": {"allowed_paths": ["project/team"]}},
        service={"injected_job_kwargs": {"_allowed_paths": ["project/team/shared", "project/other"]}},
    ) as app:
        service = http_service(app)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=service.api), base_url="http://127.0.0.1"
        ) as http:
            for directory in ("project/team", "project/other", "project/team/shared"):
                patch = f"*** Begin Patch\n*** Add File: remefs://{directory}/note.md\n+note\n*** End Patch"
                result = await http.post("/apply_patch", json={"patch": patch})
                assert result.json()["success"] == (directory == "project/team/shared"), result.text
                assert (tmp_path / "workspace" / directory / "note.md").exists() == (directory == "project/team/shared")


@pytest.mark.asyncio
async def test_index_reconciliation_and_resource_cleanup_are_independent(make_app, monkeypatch):
    async with make_app("default") as app:
        groups = app.context.components
        monkeypatch.setattr(groups["tag_index"]["default"], "reconcile", AsyncMock(side_effect=ValueError("bad tag")))
        graph = AsyncMock()
        store = groups["resource_store"]["harness"]
        cleanup = AsyncMock(wraps=store.cleanup)
        monkeypatch.setattr(groups["file_graph"]["default"], "reconcile", graph)
        monkeypatch.setattr(store, "cleanup", cleanup)
        result = await app.run_job("reconcile_indexes")
        assert not result.success and "bad tag" in str(result.answer)
        graph.assert_awaited_once()
        cleanup.assert_not_awaited()
        result = await app.run_job("cleanup_resources")
        assert result.success, result.answer
        assert result.answer == {"deleted": []}
        cleanup.assert_awaited_once()
        assert set(store.sources) == {"codex", "claude_code", "openclaw", "hermes"}


@pytest.mark.asyncio
async def test_native_overrides_and_display_budget(make_app):
    settings = {"engine": {"limits": {"input_chunk_bytes": 3}}, "limits": {"display_bytes": 16}}
    async with make_app(components={"file_system": {"default": settings}}) as app:
        fs = app.context.components["file_system"]["default"]
        assert fs.engine.input_chunk_bytes == 3
        assert fs.engine.operation_limits["max_output_bytes"] == fs.limits.max_pipe_bytes
        result = await app.run_job("shell", cmd="seq 1 100 | tail -n 1")
        assert result.success and result.answer.strip() == "100"
        assert fs.engine.native.active_streams == 0


@pytest.mark.asyncio
async def test_intersection_preserves_nested_python_limits(make_app):
    root = "remefs://project"
    task = CallScope([root])
    shell = CallScope([root], nested_python=CallScope([root], commands=["cat"]))
    restricted = CallScope([root], nested_python=CallScope([root + "/notes"], commands=["cat", "grep"]))
    async with make_app() as app:
        fs = app.context.components["file_system"]["default"]
        path = "remefs://project/note.md"
        assert (await app.run_job("shell", cmd=f"echo ok > {path}")).success
        script = f'r = reme.cat("{path}"); print(r, end=""); raise SystemExit(r.exit_code)'
        request = {"cmd": f"python -c '{script}'"}
        allowed = await fs.shell(request, scope=shell.intersect(task))
        assert allowed.exit_code == 0 and allowed.stdout == "ok\n"
        denied = await fs.shell(request, scope=restricted.intersect(task))
        assert denied.exit_code != 0 and not denied.stdout
        assert task.intersect(restricted).nested_python == restricted.nested_python
        assert shell.intersect(restricted).nested_python == CallScope([root + "/notes"], commands=["cat"])


@pytest.mark.asyncio
async def test_index_scan_skips_symlinks_without_relaxing_shell(make_app, tmp_path):
    directory = tmp_path / "workspace/project"
    directory.mkdir(parents=True)
    (directory / "note.md").write_text("---\nmemory_tags: [unique]\n---\nreal note", encoding="utf-8")
    try:
        (directory / "link.md").symlink_to("note.md")
    except OSError as exc:
        pytest.skip(f"Cannot create a symlink: {exc}")
    async with make_app("default") as app:
        result = await app.run_job("reconcile_indexes")
        assert result.success, result.answer
        match = await app.run_job("search", path="remefs://project", tags=["unique"])
        assert match.success and match.answer["total_files"] == 1
        for cmd in ("cat remefs://project/link.md", "ls remefs://project"):
            result = await app.run_job("shell", cmd=cmd)
            assert not result.success, result.answer


@pytest.mark.asyncio
@pytest.mark.parametrize("storage", ["local", "sqlite"])
@pytest.mark.parametrize("operation", ["redirect", "python", "upload", "delete", "move_parent", "replace"])
async def test_resource_mutations_wait_for_publication(make_app, monkeypatch, storage, operation):
    components = {"storage": {storage: {"backend": storage}}, "file_system": {"default": {"storage": storage}}}
    async with make_app(resource_dir="assets/raw", components=components) as app, asyncio.timeout(20):
        path = "remefs://assets/raw/session/messages.jsonl"
        assert (await app.run_job("shell", cmd="mkdir remefs://assets/raw/session")).success
        assert (await app.run_job("shell", cmd=f"echo original > {path}")).success
        assert (await app.run_job("shell", cmd="echo other > remefs://global/input")).success
        waiting = asyncio.Event()
        guard = app.context.job_guard

        def signal(group):
            if group == "context.resources":
                waiting.set()
            return guard(group)

        async def write():
            if operation == "upload":
                channel = {"data": BytesIO(b"changed"), "media": FILE}
                return await run_transfer(app.context.jobs["upload"], channel, remefs_path=path, overwrite=True)
            if operation == "python":
                return await app.run_job("python", code=f"assert reme.tee('{path}', stdin='changed').exit_code == 0")
            cmd = {
                "redirect": f"echo changed > {path}",
                "delete": f"rm {path}",
                "move_parent": "mv remefs://assets/raw/session remefs://global/old",
                "replace": f"mv remefs://global/input {path}",
            }[operation]
            return await app.run_job("shell", cmd=cmd)

        monkeypatch.setattr(app.context, "job_guard", signal)
        writer = asyncio.create_task(write())
        async with guard("context.resources"):
            await waiting.wait()
            assert not writer.done()
            assert (await app.run_job("shell", cmd=f"cat {path}")).answer.strip() == "original"
            assert (await app.run_job("shell", cmd="echo ok > remefs://project/unrelated")).success
        result = await writer
        assert result.success, result.answer
