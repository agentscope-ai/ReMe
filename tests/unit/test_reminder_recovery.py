"""Exercise paged reminder history and recovery on both persistent stores."""

import json
from datetime import UTC, datetime, timedelta
from hashlib import sha256

import pytest

pytestmark = pytest.mark.asyncio


@pytest.fixture(params=["local", "sqlite"])
def components(request):
    if request.param == "local":
        return {}
    return {"storage": {"db": {"backend": "sqlite"}}, "file_system": {"default": {"storage": "db"}}}


@pytest.mark.parametrize("action", ["mark_read", "cancel"])
async def test_batch_dedup_beyond_content_prefix(make_app, components, monkeypatch, action):
    fs = components.setdefault("file_system", {}).setdefault("default", {})
    fs["limits"] = {"max_total_read_bytes": 1024}
    async with make_app("default", components=components) as app:
        box = app.context.components["inbox"]["remy"]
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
        box = app.context.components["inbox"]["remy"]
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
        box = app.context.components["inbox"]["remy"]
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
    from reme.components.inbox import reminder_archive

    async with make_app("default", components=components) as app:
        box = app.context.components["inbox"]["remy"]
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
