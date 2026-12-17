"""Test screen capture and message delivery with synthetic inputs. Harness Jobs run in test_context_layer."""

import json
from hashlib import sha256
from unittest.mock import AsyncMock

import pytest

from reme import Application
from reme.components.connector import BaseConnector, Page, ScreenCaptureConnector
from reme.components.inbox import MessageInbox
from reme.config import resolve_app_config
from reme.core.context import ApplicationContext
from reme.core.job_scope import visible_jobs

from .file_system_support import open_filesystem

pytestmark = pytest.mark.asyncio


def application(tmp_path, *, enable=False):
    config = resolve_app_config(
        config="connector", workspace_dir=str(tmp_path), log_config=False, log_to_file=False, enable_logo=False
    )
    if enable:
        config["jobs"]["capture_screen"]["enabled"] = True
    app = Application(**config)
    app.context.schedule_cron = False
    return app


async def test_screen_capture_is_opt_in_and_recovers_per_display(tmp_path, monkeypatch):
    samples = AsyncMock(side_effect=[{"a": b"A", "b": b"B"}, {"a": b"A", "b": b"B"}, {"a": b"B"}, {"a": b"A"}])
    monkeypatch.setattr(ScreenCaptureConnector, "capture", samples)
    async with application(tmp_path) as app:
        assert "capture_screen" not in visible_jobs(app.context)
        samples.assert_not_awaited()
    async with application(tmp_path, enable=True) as app:
        denied = await app.run_job("capture_screen", _allowed_paths=["project/other"])
        assert not denied.success
        samples.assert_not_awaited()
        result = await app.run_job("capture_screen")
        assert result.success, result.answer
        assert result.answer["created"] == 2
    async with application(tmp_path, enable=True) as app:
        for count in (0, 1, 1):
            result = await app.run_job("capture_screen")
            assert result.success and result.answer["created"] == count
    folder = tmp_path / "resource/screenshots"
    assert json.loads((folder / "cursor.json").read_text()) == {"a": sha256(b"A").hexdigest()}
    assert {path.read_bytes() for path in folder.glob("*.png")} == {b"A", b"B"}
    assert len(list(folder.iterdir())) == 3
    assert not (tmp_path / "connector_state").exists()


async def test_failed_screen_write_keeps_previous_position(tmp_path, monkeypatch):
    from reme.components.connector import snapshot

    monkeypatch.setattr(ScreenCaptureConnector, "capture", AsyncMock(return_value={"display": b"png"}))
    async with application(tmp_path, enable=True) as app:
        with monkeypatch.context() as patch:
            patch.setattr(snapshot, "save", AsyncMock(side_effect=OSError("disk full")))
            assert not (await app.run_job("capture_screen")).success
        assert not (tmp_path / "resource/screenshots/cursor.json").exists()
        assert (await app.run_job("capture_screen")).answer["created"] == 1


class Events(BaseConnector):
    async def fetch(self, request):
        n = (request.cursor or {}).get("n", 0) + 1
        return Page([{"n": n}], {"n": n})


async def test_inbox_page_cursor_and_pending_batch_are_atomic(tmp_path):
    async with open_filesystem(app_context=ApplicationContext(workspace_dir=str(tmp_path))) as fs:
        async with MessageInbox(name="events", file_system=fs) as box, Events(name="source") as source:
            assert await box.collect(source) == 1
            refs = await box.take()
            assert await box.read(refs) == [{"n": 1}]
        async with MessageInbox(name="events", file_system=fs) as box, Events(name="source") as source:
            assert await box.collect(source) == 0
            assert await box.take() == refs
            await box.ack(refs)
            assert await box.collect(source) == 1
            await box.ack(refs)
            assert await box.read(await box.take()) == [{"n": 2}]
            await box.ack(await box.take())
            assert await box.state() == {"cursors": {"source": {"n": 2}}, "pages": {}, "ready": []}


async def test_invalid_and_failed_pages_leave_cursor_unchanged(tmp_path, monkeypatch):
    async with open_filesystem(app_context=ApplicationContext(workspace_dir=str(tmp_path))) as fs:
        async with MessageInbox(name="events", file_system=fs) as box, Events(name="source") as source:
            fetch = AsyncMock(
                side_effect=[Page([], {"n": 1}), Page([{}], {"n": 1}), Page([{}, {}], {"n": 2}), OSError()]
            )
            monkeypatch.setattr(source, "fetch", fetch)
            assert await box.collect(source) == 0
            for error in [ValueError, ValueError, OSError]:
                with pytest.raises(error):
                    await box.collect(source, page_size=1)
                assert await box.state() == {"cursors": {"source": {"n": 1}}}


async def test_bad_harness_log_does_not_advance_or_block_another_session(tmp_path):
    root = tmp_path / "sessions"
    folder = root / "2026/01/01"
    folder.mkdir(parents=True)
    (folder / "rollout-bad.jsonl").write_text("invalid\n")
    events = [
        {"type": "session_meta", "payload": {"id": "ok"}},
        {"type": "event_msg", "payload": {"type": "user_message", "turn_id": "a", "message": "secret=hidden"}},
        {"type": "event_msg", "payload": {"type": "task_complete", "turn_id": "a", "last_agent_message": "done"}},
    ]
    (folder / "rollout-ok.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events))
    config = resolve_app_config(workspace_dir=str(tmp_path / "out"), log_config=False, log_to_file=False)
    config["components"]["connector"]["local_codex"].update(root=str(root), start_at="beginning")
    app = Application(**config)
    app.context.schedule_cron = False
    async with app:
        result = await app.run_job("watch_codex")
        assert not result.success and result.answer["failed_files"] == 1
        saved = tmp_path / "out/resource/codex"
        assert [path.name for path in saved.glob("*.cursor.json")] == ["ok.cursor.json"]
        assert "done" in (saved / "ok.jsonl").read_text()
        assert all("hidden" not in path.read_text() for path in saved.glob("ok.*"))
