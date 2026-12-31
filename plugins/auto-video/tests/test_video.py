"""Drive the real plugin jobs with synthetic media only."""

import asyncio
import base64
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from reme import ReMe
from reme_auto_video.camera import media as camera
from reme_auto_video.live import agent, asr, media

pytestmark = pytest.mark.asyncio
PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=")
CONFIG = str(Path(__file__).resolve().parents[1] / "video.yaml")
ROOM = "https://live.bilibili.com/"


async def call(app, name, **params):
    result = await app.call(name, **params)
    assert result.success, result.metadata
    return result.answer


async def collect(app, kind):
    async with asyncio.timeout(8):
        while not (result := await call(app, "collect_" + kind))["created"]:
            await asyncio.sleep(0.02)
    return result["created"]


async def test_two_rooms_and_scoped_images(tmp_path, monkeypatch):
    async def capture(url, **kwargs):
        now = datetime.now(UTC)
        yield now, now, [(now, PNG)], b"wav"
        await asyncio.Event().wait()

    monkeypatch.setattr(media, "capture", capture)
    monkeypatch.setenv("DASHSCOPE_API_KEY", "fake")
    monkeypatch.setattr(asr, "transcribe", AsyncMock(return_value={"text": "sample"}))
    async with ReMe(config=CONFIG, workspace={"root": str(tmp_path)}, plugins=["auto-live"]) as app:
        job = "manage_live_sources"
        assert await call(app, job) == []
        assert not (await app.call(job, action="set", url=ROOM + "1.evil", enabled=True)).success
        for room in ["1?share=yes", "1", "2"]:
            await call(app, job, action="set", enabled=True, url=ROOM + room)
        count = await collect(app, "live")
        if count == 1:
            count += await collect(app, "live")
        assert count == 2
        rooms = await call(app, job, action="set", url=ROOM + "1", enabled=False)
        assert [r["running"] for r in rooms] == [False, True]
        wrapper = app.loaded_component("context_agent", "auto-live").agent_wrapper

        async def reply(query, *, injected_job_kwargs):
            with wrapper._invocation({"injected_job_kwargs": injected_job_kwargs}) as options:
                tools = {tool.name: tool for tool in options["bound_tools"]}
                items = (await tools["read_inbox"].invoke({})).answer["items"]
                assert {item["source"] for item in items} == {ROOM + "1", ROOM + "2"}
                view = tools["view_image"].invoke
                for item in items:
                    assert item["transcript"]["text"] == "sample"
                    path = item["frames"][0]["path"]
                    assert (await view({"path": path})).success
                file = tmp_path / path.removeprefix("remefs://")
                file.with_name("1.jpg").write_bytes(PNG)
                assert not (await view({"path": path.replace("0.jpg", "1.jpg")})).success
                assert not (await tools["shell"].invoke({"cmd": f"rm {path}"})).success
                file.write_bytes(PNG + b"changed")
                changed = await view({"path": path})
                assert changed.metadata["file_system"]["error"]["code"] == "source_expired"
            return {"status": "completed"}

        wrapper.reply = reply
        assert (await call(app, "run_auto_live"))["status"] == "completed"
        assert not (await call(app, "collect_live"))["created"]
        assert len(await call(app, job, action="remove", url=ROOM + "2")) == 1


async def test_camera_requires_enable_and_releases_device(tmp_path, monkeypatch):
    opened, closed = asyncio.Event(), asyncio.Event()

    async def capture(**kwargs):
        opened.set()
        try:
            now = datetime.now(UTC)
            yield now, now, [(now, PNG)], None
            await asyncio.Event().wait()
        finally:
            closed.set()

    monkeypatch.setattr(camera, "capture", capture)
    async with ReMe(config=CONFIG, workspace={"root": str(tmp_path)}, lazy_components=True) as app:
        assert not (await call(app, "manage_agent", action="list", agent_name="auto-camera"))[0]["enabled"]
        await call(app, "manage_agent", action="disable", agent_name="auto-camera")
        assert not (await call(app, "collect_camera"))["created"]
        await asyncio.sleep(0)
        assert not opened.is_set()
        await call(app, "manage_agent", action="enable", agent_name="auto-camera")
        assert await collect(app, "camera") == 1
        assert opened.is_set()
        await call(app, "manage_agent", action="disable", agent_name="auto-camera")
        assert closed.is_set()
        closed.clear()
        await call(app, "manage_agent", action="enable", agent_name="auto-camera")
        assert await collect(app, "camera") == 1
        await app.schedules.set_paused("collect_camera", True)
        await asyncio.wait_for(closed.wait(), 3)
        await call(app, "manage_agent", action="disable", agent_name="auto-camera")
        await app.schedules.set_paused("collect_camera", False)
        assert not (await call(app, "collect_camera"))["created"]


async def test_recover_interrupted_transcription(tmp_path, monkeypatch):
    transcribing = asyncio.Event()

    async def pause(audio, **kwargs):
        transcribing.set()
        await asyncio.Event().wait()

    async def capture(url, **kwargs):
        now = datetime.now(UTC)
        yield now, now, [(now, PNG)], b"original"
        await asyncio.Event().wait()

    monkeypatch.setenv("DASHSCOPE_API_KEY", "fake")
    monkeypatch.setattr(asr, "transcribe", pause)
    monkeypatch.setattr(media, "capture", capture)
    options = dict(config=CONFIG, workspace={"root": str(tmp_path)}, plugins=["auto-live"])
    async with ReMe(**options) as app:
        await call(app, "manage_live_sources", action="set", url=ROOM + "9", enabled=True)
        await call(app, "collect_live")
        await asyncio.wait_for(transcribing.wait(), 3)

    async def idle(url, **kwargs):
        await asyncio.Event().wait()
        yield

    monkeypatch.setattr(media, "capture", idle)
    monkeypatch.setattr(asr, "transcribe", AsyncMock(return_value={"text": "recovered"}))
    async with ReMe(**options) as app:
        assert await collect(app, "live") == 1
        assert asr.transcribe.await_args.args == (b"original",)
        assert not (await call(app, "collect_live"))["created"]


async def test_room_recovers_after_one_disconnect_event(tmp_path, monkeypatch):
    retries = AsyncMock()

    async def capture(url, **kwargs):
        if retries.await_count < 5:
            raise RuntimeError("offline")
        now = datetime.now(UTC)
        yield now, now, [(now, PNG)], None
        await asyncio.Event().wait()

    monkeypatch.setattr(media, "capture", capture)
    monkeypatch.setattr(agent, "sleep", retries)
    async with ReMe(config=CONFIG, workspace={"root": str(tmp_path)}, plugins=["auto-live"]) as app:
        await call(app, "manage_live_sources", action="set", url=ROOM + "1", enabled=True)
        assert await collect(app, "live") == 1
        assert await collect(app, "live") == 1
        (room,) = await call(app, "manage_live_sources")
        assert room["enabled"] and room["running"] and room["error"] is None
        inbox = (await app.component("context_agent", "auto-live")).inbox
        first, second = (await inbox.state())["ready"]
        assert first["item"]["status"] == "disconnected"
        assert second["item"]["frames"]
