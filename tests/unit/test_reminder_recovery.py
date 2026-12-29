"""Exercise paged reminder history and recovery on both persistent stores."""

import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from hashlib import sha256

import pytest

from reme.core.schema.file_system_error import FileSystemError
from reme.plugins.file_system.components.storage.local import LocalStorage


@pytest.mark.parametrize("storage_workspace", ["local", "sftp"], indirect=True)
async def test_full_content_verified_inbox_keeps_room_for_receipts(storage_workspace, monkeypatch):
    start, _ = storage_workspace
    original = LocalStorage._info

    def coarse_stat(self, *args, **kwargs):
        info = original(self, *args, **kwargs)
        return replace(info, change_token=None) if info.kind == "file" else info

    monkeypatch.setattr(LocalStorage, "_info", coarse_stat)

    def inbox(app):
        box = app.loaded_component("context_agent", "remy").inbox
        fs = box.file_system
        fs.limits = fs.limits.model_copy(update={"max_total_read_bytes": 4096})
        return box

    accepted = []
    async with start("default") as app:
        box = inbox(app)
        with pytest.raises(FileSystemError, match="inbox capacity"):
            for i in range(10):
                row = await box.manage("add", source="news", priority="P1", content=f"{i}" + "x" * 350)
                accepted.append(row["notice_id"])
        assert len(accepted) >= 2

    async with start("default") as app:
        box = inbox(app)
        assert [row["notice_id"] for row in await box.manage()] == accepted
        for key in accepted:
            await box.record_receipt(key, "delivered")
            await box.record_receipt(key, "user_read")
            assert (await box.manage("mark_read", notice_id=key))["status"] == "read"
        assert await box.manage() == []


@pytest.fixture
def components(storage):
    if storage == "local":
        return {}
    return {"storage": {"db": {"backend": "sqlite"}}, "file_system": {"default": {"storage": "db"}}}


@pytest.mark.parametrize("action", ["mark_read", "cancel"])
async def test_batch_dedup_beyond_content_prefix(make_app, components, monkeypatch, action):
    fs = components.setdefault("file_system", {}).setdefault("default", {})
    fs["limits"] = {"max_total_read_bytes": 1024}
    async with make_app("default", components=components) as app:
        box = (await app.component("context_agent", "remy")).inbox
        now = datetime.now(UTC) - timedelta(days=21)
        monkeypatch.setattr(box, "_now", lambda: now)

        async def add(batch, source="news"):
            return await box.manage("add", source=source, priority="P1", content="x" * 285, batch=[batch])

        # Force two different batches onto the same first suffix byte, reaching depth 18.
        batches = list(range(1, 18))
        prefix = sha256(json.dumps([17]).encode()).hexdigest()[:2]
        batches.append(next(i for i in range(18, 10000) if sha256(json.dumps([i]).encode()).hexdigest()[:2] == prefix))
        for depth, batch in enumerate(batches, 1):
            notice = await add(batch)
            assert notice["status"] == "pending"
            key = notice["notice_id"]
            closed = await box.manage(action, source="news" if action == "cancel" else None, notice_id=key)
            if depth >= 15:
                async with box.files() as files:
                    assert await files.read_blob(box.records_dir.child(key[2 : 2 + depth * 2] + ".jsonl"))
                now += timedelta(minutes=1)
                assert await add(-batch) == closed
            now += timedelta(hours=25)
            assert await add(batch) == closed
        assert (await add(batch, "other"))["status"] == "pending"

        def unavailable(*args, **kwargs):
            raise OSError("cannot enumerate archive")

        with monkeypatch.context() as patch:
            patch.setattr(box.file_system.storage, "iterdir", unavailable)
            assert await add(batch) == closed
            with pytest.raises(OSError, match="cannot enumerate archive"):
                await add(-1)
        assert not await box.manage(source="news")


@pytest.mark.parametrize("remove", ["none", "inbox", "recent", "both"])
async def test_recent_reads_survive_empty_inbox_removal(make_app, components, monkeypatch, remove):
    async with make_app("default", components=components) as app:
        box = (await app.component("context_agent", "remy")).inbox
        first = await box.manage("add", source="news", priority="P1", content="first")
        first = await box.manage("mark_read", notice_id=first["notice_id"])
        async with box.files() as files:
            empty = await files.read_blob(box.state_path)
            assert json.loads(empty.data) == {}
            if remove in ("inbox", "both"):
                await files.unlink(box.state_path, expected_token=empty.change_token)
            if remove in ("recent", "both"):
                recent = await files.read_blob(box.recent_path)
                await files.unlink(box.recent_path, expected_token=recent.change_token)

    async with make_app("default", components=components) as app:
        box = (await app.component("context_agent", "remy")).inbox
        window = {"source": "news", "include_read_hours": 24}
        assert await box.manage(**window) == [first]
        second = await box.manage("add", source="news", priority="P1", content="second")
        assert await box.manage(**window) == [first, second]
        assert await box.manage(source="other", include_read_hours=24) == []
        later = box._now() + timedelta(hours=25)
        monkeypatch.setattr(box, "_now", lambda: later)
        assert await box.manage(**window) == [second]
        assert await box.manage(source="news", status="all") == [first, second]


async def test_failed_index_rebuild_never_publishes_empty_window(make_app, components, monkeypatch):
    from reme.plugins.context.components.inbox import reminder_archive

    async with make_app("default", components=components) as app:
        box = (await app.component("context_agent", "remy")).inbox
        note = await box.manage("add", source="news", priority="P1", content="first")
        read = await box.manage("mark_read", notice_id=note["notice_id"])
        async with box.files() as files:
            blob = await files.read_blob(box.state_path)
            await files.unlink(box.state_path, expected_token=blob.change_token)

        async def fail(*args):
            raise OSError("archive unavailable")

        with monkeypatch.context() as patch:
            patch.setattr(reminder_archive, "history", fail)
            pending = await box.manage("add", source="news", priority="P1", content="second")
            with pytest.raises(OSError, match="archive unavailable"):
                await box.manage(source="news", include_read_hours=24)
        assert await box.manage(source="news", include_read_hours=24) == [read, pending]
