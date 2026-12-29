"""Drive the real plugin jobs with synthetic media only."""

import asyncio
import base64
from datetime import UTC, datetime
from unittest.mock import AsyncMock

import pytest

from reme import ReMe
from reme.plugins.context_agent.runtime.tools import invoke_tool
from reme_auto_video.camera import media as camera
from reme_auto_video.live import asr, media

pytestmark = pytest.mark.asyncio
PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=")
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
    async with ReMe(workspace={"root": str(tmp_path)}, plugins=["auto-live"]) as app:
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
        wrapper = app.graph.items["agent_wrapper", "default"]

        async def reply(query, **kwargs):
            args = wrapper._session_options(kwargs)["injected_job_kwargs"]

            async def tool(name, **params):
                return await invoke_tool(app.job_manager.jobs[name], params, args, {name})

            items = (await tool("read_inbox")).answer["items"]
            assert {item["source"] for item in items} == {ROOM + "1", ROOM + "2"}
            for item in items:
                assert item["transcript"]["text"] == "sample"
                path = item["frames"][0]["path"]
                assert not (await tool("view_image", path=path.replace("0.jpg", "1.jpg"))).success
                assert (await tool("view_image", path=path)).success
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
    async with ReMe(workspace={"root": str(tmp_path)}, plugins=["auto-camera", "auto-live"]) as app:
        assert not (await call(app, "collect_camera"))["created"]
        await asyncio.sleep(0)
        assert not opened.is_set()
        await call(app, "manage_agent", action="enable", agent_name="auto-camera")
        assert await collect(app, "camera") == 1
        assert opened.is_set()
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
    options = dict(workspace={"root": str(tmp_path)}, plugins=["auto-live"])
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


async def test_offline_room_is_paused_after_one_stop_event(tmp_path, monkeypatch):
    async def offline(url, **kwargs):
        raise RuntimeError("offline")
        yield

    monkeypatch.setattr(media, "capture", offline)
    async with ReMe(workspace={"root": str(tmp_path)}, plugins=["auto-live"]) as app:
        await call(app, "manage_live_sources", action="set", url=ROOM + "1", enabled=True)
        assert await collect(app, "live") == 1
        assert not (await call(app, "collect_live"))["created"]
        async with asyncio.timeout(3):
            while (await call(app, "manage_live_sources"))[0]["enabled"]:
                await asyncio.sleep(0.05)
        inbox = await app.component("inbox", "auto-live")
        (entry,) = (await inbox.state())["ready"]
        assert entry["item"]["status"] == "disconnected"
