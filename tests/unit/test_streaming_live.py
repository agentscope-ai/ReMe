"""Dynamic livestream sources, capture and delivery to the Proactive inbox."""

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
from reme.core.registry import R
from reme.schema.speech import ASRResult
from reme.steps.proactive.connector import streaming_live as live
from .proactive_helpers import running_system

pytestmark = pytest.mark.asyncio

ROOM = "https://live.bilibili.com/8178490"


def subscription(url=ROOM):
    return {"name": "News", "runtime_names": ["proactive_live"], "binding": {"type": "livestream", "url": url}}


@pytest_asyncio.fixture(name="collector")
async def fixture_collector(tmp_path):
    runtimes = [{"agent_type": "event", "agent_name": "proactive_live"}]
    async with running_system(tmp_path, runtimes=runtimes) as (manager, context, _):
        config = resolve_app_config(config="proactive", log_config=False)["components"]["connector_manager"]["default"]
        async with ConnectorManager(app_context=context, allowed_providers=config["allowed_providers"]) as connectors:
            context.components["connector_manager"] = {"default": connectors}
            yield manager, context, connectors


@pytest.mark.parametrize("expected", ["ts", "flv"])
async def test_configured_room_prefers_hls_with_flv_fallback(monkeypatch, expected):
    assert R.get("step", "streaming_live_step") is live.StreamingLiveStep

    def respond(request):
        assert request.url.params["room_id"] == "8178490"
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
                audio.writeframes(bytes(32000))
            if start == 1:
                await transcribing.wait()
                await connectors.update(options.source_id, runtime_names=["alternate"])
                second_window.set()
            yield live.CapturedWindow(stage, [0], start, start + 1, datetime.now(timezone.utc))

        await asyncio.Event().wait()

    async def transcribe(_audio, **_kwargs):
        transcribing.set()
        await second_window.wait()
        sentence = {"begin_time": 10, "end_time": 500, "text": "News"}
        return ASRResult(text="News", model="test", raw={"output": {"sentence": sentence}})

    monkeypatch.setattr(live, "capture_windows", capture)
    monkeypatch.setattr(live, "resolve_source", AsyncMock(side_effect=lambda options: options))
    asr = Mock(spec=live.BaseASR)
    asr.transcribe.side_effect = transcribe
    context.components["asr"] = {"default": asr}
    result = await context.jobs["manage_connector"](action="create", **subscription())
    assert result.success, result.answer
    source_id = result.answer["source_id"]
    assert await manager.runtimes["alternate"].inbox.wait(timeout=5)
    assert asr.transcribe.await_count == 2
    for index, name in enumerate(("proactive_live", "alternate")):
        (entry,) = (await manager.runtimes[name].inbox.read(state="pending"))["items"]
        event = entry["item"]
        assert event["source"] == "streaming_live" and entry["source_ref"]["source_id"] == source_id
        metadata, manifest = (tmp_path / path for path in event["paths"])
        assert manifest.name == "segment.json" and metadata == manifest.with_name("metadata.json")
        assert manifest.parent.parent == tmp_path / "resource/streaming_live" / source_id
        segment = live.StreamingLiveSegment.model_validate_json(manifest.read_text())
        assert (segment.media_start_ms, segment.media_end_ms) == (index * 1000, (index + 1) * 1000)
        with Image.open(manifest.parent / segment.frames[0].path) as image:
            assert image.getpixel((0, 0)) == (index, 0, 0)
        assert (manifest.parent / segment.audio.path).read_bytes() == asr.transcribe.await_args_list[index].args[0]
        transcript = json.loads((manifest.parent / segment.transcript_path).read_text())
        assert transcript["text"] == "News" and transcript["cues"] == [{"start_ms": 10, "end_ms": 500, "text": "News"}]


async def test_two_rooms_can_pause_resume_and_restore_independently(collector, tmp_path, monkeypatch):
    _, _, connectors = collector
    assert not connectors.tasks and "preset:streaming_live_loop" not in connectors.presets()
    started = asyncio.Queue()

    async def start(_runner, command, *_args, **_kwargs):
        process = Mock(returncode=None, stdout=asyncio.StreamReader(), stderr=asyncio.StreamReader(), wait=AsyncMock())
        started.put_nowait((command[command.index("-i") + 1], process))
        return process

    def kill(process):
        process.stdout.feed_eof()
        process.stderr.feed_eof()

    monkeypatch.setattr(live, "resolve_source", AsyncMock(side_effect=lambda options: options))
    monkeypatch.setattr(live.LocalProcessBackend, "_start_process", start)
    monkeypatch.setattr(live.LocalProcessBackend, "_kill_process", staticmethod(kill))
    other = "https://live.bilibili.com/2"
    async with asyncio.timeout(8):
        first = (await connectors.create(subscription()))["source_id"]
        _, first_process = await started.get()
        second = (await connectors.create(subscription(other)))["source_id"]
        _, second_process = await started.get()
        assert first != second
        await connectors.update(first, enabled=False)
        first_process.wait.assert_awaited_once()
        second_process.wait.assert_not_awaited()
        alias = "https://live.bilibili.com/blanc/8178490?from=share"
        duplicate = await connectors.create(subscription(alias))
        assert duplicate["source_id"] == first and not duplicate["enabled"]
        await connectors.close()
        second_process.wait.assert_awaited_once()
        await connectors.start()
        assert (await started.get())[0] == other and not (await connectors.status(first))["enabled"]
        await connectors.update(first, enabled=True)
        assert (await started.get())[0] == ROOM
        await connectors.close()
    assert not list(tmp_path.rglob(".capture-*"))


async def test_provider_policy_applies_to_new_and_restored_sources(collector, monkeypatch):
    _, context, connectors = collector

    async def resolve(_options):
        await asyncio.Event().wait()

    resolve_source = AsyncMock(side_effect=resolve)
    monkeypatch.setattr(live, "resolve_source", resolve_source)
    for url in (
        "https://example.org/live.m3u8",
        "https://live.bilibili.com.example.org/1",
        "https://www.bilibili.com/video/1",
    ):
        with pytest.raises(ValueError):
            await connectors.create(subscription(url))
    source_id = (await connectors.create(subscription()))["source_id"]
    await connectors.close()
    resolve_source.reset_mock()
    async with ConnectorManager(app_context=context, allowed_providers=[]) as restricted:
        with pytest.raises(ValueError):
            await restricted.create(subscription("https://live.bilibili.com/2"))
        with pytest.raises(ValueError):
            await restricted.update(source_id, enabled=True)
        assert not restricted.tasks
        resolve_source.assert_not_awaited()


async def test_disconnect_notice_recovers_original_recipient_and_source(collector, monkeypatch):
    manager, _, connectors = collector
    other = "https://live.bilibili.com/2"

    async def resolve(options):
        if options.uri == other:
            await asyncio.Event().wait()
        raise live.SourceResolutionError("offline")

    resolve_source = AsyncMock(side_effect=resolve)
    monkeypatch.setattr(live, "resolve_source", resolve_source)
    sibling = (await connectors.create(subscription(other)))["source_id"]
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
    assert entry["source_ref"]["source_id"] == source_id and entry["source_ref"]["name"] == "News"
    assert (await connectors.status(source_id))["pending_delivery_count"] == 0
