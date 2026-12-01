"""Dynamic livestream subscriptions and the independent camera collection Job."""

# pylint: disable=missing-function-docstring,protected-access

import asyncio
from datetime import datetime, timezone
import json
from unittest.mock import AsyncMock, Mock
import wave

import httpx
from PIL import Image
import pytest
import pytest_asyncio

from reme.components.proactive.connector import ConnectorManager
from reme.config import resolve_app_config
from reme.schema.speech import ASRResult
from reme.steps.proactive.connector import streaming_camera as camera
from reme.steps.proactive.connector import streaming_live as live
from reme.steps.proactive.connector._video_capture import CapturedWindow
from reme.utils.local_backend import LocalProcessBackend
from .proactive_helpers import running_system

pytestmark = pytest.mark.asyncio

ROOM = "https://live.bilibili.com/123"
SECOND_ROOM = "https://live.bilibili.com/456"


def subscription(url=ROOM):
    return {"name": "Live room", "runtime_names": ["proactive_live"], "binding": {"type": "livestream", "url": url}}


@pytest_asyncio.fixture(name="collector")
async def fixture_collector(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "resolve_source", AsyncMock(side_effect=lambda options: options))
    runtimes = [{"agent_type": "event", "agent_name": "proactive_live"}]
    async with running_system(tmp_path, runtimes=runtimes) as (manager, context, _):
        config = resolve_app_config(config="proactive", log_config=False)["components"]["connector_manager"]["default"]
        async with ConnectorManager(app_context=context, allowed_providers=config["allowed_providers"]) as connectors:
            context.components["connector_manager"] = {"default": connectors}
            yield manager, context, connectors


@pytest.mark.parametrize("expected", ["ts", "flv"])
async def test_room_prefers_hls_with_flv_fallback(monkeypatch, expected):
    def respond(request):
        assert request.url.params["room_id"] == "123"
        streams = []
        for kind, protocol in [("flv", "http_stream"), ("ts", "http_hls")]:
            if kind == "flv" or expected == "ts":
                codec = {"codec_name": "avc", "base_url": f"/{kind}", "url_info": [{"host": "https://cdn.test"}]}
                streams.append({"protocol_name": protocol, "format": [{"format_name": kind, "codec": [codec]}]})
        data = {"live_status": 1, "playurl_info": {"playurl": {"stream": streams}}}
        return httpx.Response(200, json={"code": 0, "data": data})

    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    monkeypatch.setattr(live.httpx, "AsyncClient", lambda **_: client)
    source = await live.resolve_source(live._CaptureOptions(uri=ROOM, source_id="demo"))
    assert source.uri == f"https://cdn.test/{expected}"
    assert source.headers["Referer"] == ROOM


async def test_capture_continues_during_asr_and_publishes_both_windows(collector, tmp_path, monkeypatch):
    manager, context, connectors = collector
    await manager.create({"agent_type": "event", "agent_name": "alternate"})
    transcribing, second_window = asyncio.Event(), asyncio.Event()

    async def capture(*, directory, options):
        for start in range(2):
            stage = directory / f".capture-{start}"
            (stage / "frames").mkdir(parents=True)
            Image.new("RGB", (8, 8), color=(start, 0, 0)).save(stage / "frames/000001.png")
            with wave.open(str(stage / "audio.wav"), "wb") as audio:
                audio.setparams((1, 2, 16000, 0, "NONE", ""))
                audio.writeframes(bytes([start]) * 32000)
            if start == 1:
                await transcribing.wait()
                await connectors.update(options.source_id, runtime_names=["alternate"])
                second_window.set()
            yield CapturedWindow(stage, [0], start, start + 1, datetime.now(timezone.utc))

        await asyncio.Event().wait()

    async def transcribe(_audio, **_kwargs):
        transcribing.set()
        await second_window.wait()
        sentence = {"begin_time": 10, "end_time": 500, "text": "News"}
        return ASRResult(text="News", model="test", raw={"output": {"sentence": sentence}})

    monkeypatch.setattr(live, "capture_windows", capture)
    asr = Mock(spec=live.BaseASR)
    asr.transcribe.side_effect = transcribe
    context.components["asr"] = {"default": asr}
    result = await context.jobs["manage_connector"](action="create", **subscription())
    assert result.success, result.answer
    source_id = result.answer["source_id"]
    with pytest.raises(ValueError, match=source_id):
        await connectors.create({**subscription(), "runtime_names": ["proactive_live", "alternate"]})
    assert await manager.runtimes["alternate"].inbox.wait(timeout=5)
    for index, name in enumerate(("proactive_live", "alternate")):
        (entry,) = (await manager.runtimes[name].inbox.read(state="pending"))["items"]
        assert entry["source_ref"]["source_id"] == source_id
        manifest = tmp_path / entry["item"]["paths"][-1]
        assert manifest.parent.parent == tmp_path / "resource/streaming_live" / source_id
        segment = live.StreamingLiveSegment.model_validate_json(manifest.read_text())
        assert (segment.media_start_ms, segment.media_end_ms) == (index * 1000, (index + 1) * 1000)
        assert (manifest.parent / segment.frames[0].path).is_file()
        assert (manifest.parent / segment.audio.path).read_bytes() == asr.transcribe.await_args_list[index].args[0]
        transcript = json.loads((manifest.parent / segment.transcript_path).read_text())
        assert transcript["text"] == "News" and transcript["cues"] == [{"start_ms": 10, "end_ms": 500, "text": "News"}]


async def test_two_rooms_can_pause_resume_and_restore_independently(collector, tmp_path, monkeypatch):
    _, context, connectors = collector
    assert not connectors.sources and not connectors.tasks
    assert all(preset["source"] != "streaming_live" for preset in connectors.presets().values())
    for url in ("https://example.org/live.m3u8", "https://live.bilibili.com.example.org/1", f"{ROOM}/video"):
        with pytest.raises(ValueError):
            await connectors.create(subscription(url))
    started = asyncio.Queue()

    async def start(_runner, command, *_args, **_kwargs):
        process = Mock(returncode=None, stdout=asyncio.StreamReader(), stderr=asyncio.StreamReader(), wait=AsyncMock())
        started.put_nowait((command[command.index("-i") + 1], process))
        return process

    def kill(process):
        process.stdout.feed_eof()
        process.stderr.feed_eof()

    monkeypatch.setattr(LocalProcessBackend, "_start_process", start)
    monkeypatch.setattr(LocalProcessBackend, "_kill_process", staticmethod(kill))
    async with asyncio.timeout(8):
        first = (await connectors.create(subscription()))["source_id"]
        _, first_process = await started.get()
        second = (await connectors.create(subscription(SECOND_ROOM)))["source_id"]
        _, second_process = await started.get()
        assert first != second
        await connectors.update(first, enabled=False)
        first_process.wait.assert_awaited_once()
        second_process.wait.assert_not_awaited()
        duplicate = await connectors.create(subscription("https://live.bilibili.com/blanc/123?from=share"))
        assert duplicate["source_id"] == first and not duplicate["enabled"]
        await connectors.close()
        second_process.wait.assert_awaited_once()
        async with ConnectorManager(app_context=context, allowed_providers=[]) as restricted:
            assert not restricted.tasks
            with pytest.raises(ValueError):
                await restricted.create(subscription())
            with pytest.raises(ValueError):
                await restricted.update(first, enabled=True)
        config_path = connectors.source_directory(second) / "config.json"
        saved = json.loads(config_path.read_text())
        saved["binding"]["url"] = f"{SECOND_ROOM}#share"
        config_path.write_text(json.dumps(saved))
        await connectors.start()
        assert (await started.get())[0] == SECOND_ROOM and not (await connectors.status(first))["enabled"]
        await connectors.update(first, enabled=True)
        assert (await started.get())[0] == ROOM
        await connectors.close()
    assert not list(tmp_path.rglob(".capture-*"))


async def test_disconnect_notice_recovers_original_recipient_and_source(collector, monkeypatch):
    manager, _, connectors = collector

    async def resolve(options):
        if options.uri == SECOND_ROOM:
            await asyncio.Event().wait()
        raise live.SourceResolutionError("offline")

    resolve_source = AsyncMock(side_effect=resolve)
    monkeypatch.setattr(live, "resolve_source", resolve_source)
    sibling = (await connectors.create(subscription(SECOND_ROOM)))["source_id"]
    blocked = asyncio.Event()

    async def full(**_kwargs):
        blocked.set()
        return {"deliveries": {}, "rejected": {}, "errors": {"proactive_live": "inbox full"}}

    async with asyncio.timeout(10):
        with monkeypatch.context() as patch:
            delivery = AsyncMock(side_effect=full)
            patch.setattr(manager, "deliver_events", delivery)
            source_id = (await connectors.create(subscription()))["source_id"]
            await blocked.wait()
            assert sum(call.args[0].uri == ROOM for call in resolve_source.await_args_list) > 1
            (event,) = delivery.await_args.kwargs["events"]
            await connectors.update(source_id, runtime_names=[], name="Renamed")
            await connectors.close()
        await connectors.start()
        while (await connectors.status(source_id))["enabled"]:
            await asyncio.sleep(0.01)
    assert (await connectors.status(sibling))["enabled"] and not connectors.tasks[sibling].done()
    (entry,) = (await manager.runtimes["proactive_live"].inbox.read(state="pending"))["items"]
    assert entry["item"]["id"] == event.id and "reconnect_exhausted" in entry["item"]["description"]
    assert entry["source_ref"]["source_id"] == source_id and entry["source_ref"]["name"] == "Live room"
    assert (await connectors.status(source_id))["pending_delivery_count"] == 0
    monkeypatch.setattr(live, "_MAX_RECONNECT_ATTEMPTS", 0)
    await connectors.update(source_id, enabled=True)
    await asyncio.wait_for(connectors.tasks[source_id], timeout=3)
    assert not (await connectors.status(source_id))["enabled"]


@pytest.mark.parametrize(
    ("platform", "device", "driver", "selector", "invalid"),
    [
        ("darwin", "default", "avfoundation", "default:none", "0"),
        ("linux", "/dev/video1", "v4l2", "/dev/video1", "/dev/video1/../../etc/passwd"),
        ("win32", "USB Camera", "dshow", "video=USB Camera", "Camera:audio=Microphone"),
    ],
)
async def test_camera_selects_only_video(monkeypatch, platform, device, driver, selector, invalid):
    monkeypatch.setattr(camera, "platform", platform)
    options = camera._CameraOptions(device=device)
    args = options.input_stream_args()
    assert args[args.index("-f") + 1] == driver and args[args.index("-i") + 1] == selector
    assert "-an" in args and args[args.index("-map") + 1] == "0:v:0"
    with pytest.raises(ValueError):
        options.model_copy(update={"device": invalid}).input_stream_args()
    if platform == "darwin":
        for reserved in ("Capture screen 0", "default:0"):
            with pytest.raises(ValueError):
                camera.camera_input(reserved)


async def test_camera_job_opens_only_while_its_preset_is_enabled(collector, monkeypatch, tmp_path):
    manager, context, connectors = collector
    name = "streaming_camera_loop"
    source_id = f"preset:{name}"
    config = context.app_config.jobs[name].model_dump()
    config["steps"][0]["device"] = "Fixture camera"
    monkeypatch.setattr(camera, "platform", "darwin")
    activity = []

    def camera_job():
        job_type = context.registry.get("job", config["backend"])
        job = job_type(name=name, app_context=context, **config)
        context.jobs[name] = job
        return job

    async def capture(*, options, directory):
        assert options.device == "Fixture camera"
        activity.append("open")
        try:
            stage = directory / f".synthetic-{len(activity)}"
            (stage / "frames").mkdir(parents=True)
            Image.new("RGB", (8, 8)).save(stage / "frames/000001.png")
            yield CapturedWindow(stage, [0], 0, 1, datetime.now(timezone.utc))
            await asyncio.Event().wait()
        finally:
            activity.append("close")

    monkeypatch.setattr(camera, "capture_windows", capture)
    process = Mock(side_effect=AssertionError("unexpected process"))
    monkeypatch.setattr(LocalProcessBackend, "_start_process", process)
    async with asyncio.timeout(12):
        async with camera_job():
            item = next(item for item in await connectors.list_sources() if item["source_id"] == source_id)
            assert item["available"] and not item["enabled"] and item["runtime_names"] == []
            updated = await connectors.update(source_id, name="Local video", runtime_names=["proactive_live"])
            assert not updated["enabled"] and not activity
            await connectors.update(source_id, enabled=True)
            inbox = manager.runtimes["proactive_live"].inbox
            assert await inbox.wait(timeout=3)
            (entry,) = (await inbox.read(state="pending"))["items"]
            assert entry["source_ref"] == {"source_id": source_id, "name": "Local video", "trigger_type": "event"}
            manifest = tmp_path / entry["item"]["paths"][0]
            assert manifest.parent.parent.parent == tmp_path / "resource/streaming_camera"
            metadata = json.loads(manifest.read_text())
            assert metadata["source"] == "streaming_camera"
            (frame,) = metadata["files"]
            assert frame["offset_ms"] == 0 and (manifest.parent / frame["path"]).is_file()
            await connectors.update(source_id, enabled=True)
            await connectors.update(source_id, name="Renamed")
            assert activity == ["open"] and not connectors.tasks
        assert activity == ["open", "close"]
        async with camera_job():
            while len(activity) != 3:
                await asyncio.sleep(0.01)
            await connectors.update(source_id, enabled=False)
            assert activity == ["open", "close", "open", "close"]
        async with camera_job():
            assert not (await connectors.status(source_id))["enabled"]
            assert activity == ["open", "close", "open", "close"]
    process.assert_not_called()
