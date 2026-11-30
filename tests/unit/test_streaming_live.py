"""Fixed livestream resolution, capture and delivery to the Proactive inbox."""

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
from reme.core.context import RuntimeContext
from reme.core.registry import R
from reme.schema.speech import ASRResult
from reme.steps.proactive.connector import streaming_live as live
from .proactive_helpers import running_system

pytestmark = pytest.mark.asyncio

PRESET = "preset:streaming_live_loop"


@pytest_asyncio.fixture(name="collector")
async def fixture_collector(tmp_path):
    runtimes = [{"agent_type": "event", "agent_name": "proactive_live"}]
    async with running_system(tmp_path, runtimes=runtimes) as (manager, context, _):
        options = context.app_config.jobs["streaming_live_loop"].steps[0].model_dump()
        step = live.StreamingLiveStep(
            app_context=context,
            uri="https://cdn.test/live.m3u8",
            source_id="demo",
            **options,
        )
        async with ConnectorManager(app_context=context, agent_manager=manager) as connectors:
            yield step, manager, connectors


@pytest.mark.parametrize("expected", ["ts", "flv"])
async def test_configured_room_prefers_hls_with_flv_fallback(monkeypatch, expected):
    job = resolve_app_config(config="proactive", log_config=False)["jobs"]["streaming_live_loop"]
    assert job["enabled"] and R.get("step", job["steps"][0]["backend"]) is live.StreamingLiveStep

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
    source = await live.resolve_source(live._CaptureOptions(**job))
    assert source.uri == f"https://cdn.test/{expected}"
    assert source.headers["Referer"] == job["uri"]


async def test_capture_continues_during_asr_and_publishes_both_windows(collector, tmp_path, monkeypatch):
    step, manager, connectors = collector
    await manager.create({"agent_type": "event", "agent_name": "alternate"})
    second_window = asyncio.Event()

    async def capture(*, directory, options):
        for start in range(options.max_segments):
            stage = directory / f".capture-{start}"
            (stage / "frames").mkdir(parents=True)
            Image.new("RGB", (8, 8), color=(start, 0, 0)).save(stage / "frames/000001.png")
            with wave.open(str(stage / "audio.wav"), "wb") as audio:
                audio.setparams((1, 2, 16000, 0, "NONE", ""))
                audio.writeframes(bytes(32000))
            if start == 1:
                await connectors.update(PRESET, runtime_names=["alternate"])
                second_window.set()
            yield live.CapturedWindow(stage, [0], start, start + 1, datetime.now(timezone.utc))

    async def transcribe(_audio, **_kwargs):
        await second_window.wait()
        sentence = {"begin_time": 10, "end_time": 500, "text": "News"}
        return ASRResult(text="News", model="test", raw={"output": {"sentence": sentence}})

    monkeypatch.setattr(live, "capture_windows", capture)
    asr = Mock(spec=live.BaseASR)
    asr.transcribe.side_effect = transcribe
    async with asyncio.timeout(5):
        assert (await step(max_segments=2, asr=asr)).answer["segments"] == 2
    assert asr.transcribe.await_count == 2
    for index, name in enumerate(("proactive_live", "alternate")):
        (entry,) = (await manager.runtimes[name].inbox.read(state="pending"))["items"]
        event = entry["item"]
        assert event["source"] == "streaming_live" and entry["source_ref"]["source_id"] == PRESET
        metadata, manifest = (tmp_path / path for path in event["paths"])
        assert manifest.name == "segment.json" and metadata == manifest.with_name("metadata.json")
        assert manifest.parent.parent == tmp_path / "resource/streaming_live/demo"
        segment = live.StreamingLiveSegment.model_validate_json(manifest.read_text())
        assert (segment.media_start_ms, segment.media_end_ms) == (index * 1000, (index + 1) * 1000)
        with Image.open(manifest.parent / segment.frames[0].path) as image:
            assert image.getpixel((0, 0)) == (index, 0, 0)
        assert (manifest.parent / segment.audio.path).read_bytes() == asr.transcribe.await_args_list[index].args[0]
        transcript = json.loads((manifest.parent / segment.transcript_path).read_text())
        assert transcript["text"] == "News" and transcript["cues"] == [{"start_ms": 10, "end_ms": 500, "text": "News"}]


async def test_pause_reaps_ffmpeg_and_resume_restarts_capture(collector, tmp_path, monkeypatch):
    step, _, connectors = collector
    stop, started, killed = asyncio.Event(), asyncio.Queue(), asyncio.Queue()

    async def start(*_args, **_kwargs):
        process = Mock(returncode=None, stdout=asyncio.StreamReader(), stderr=asyncio.StreamReader(), wait=AsyncMock())
        started.put_nowait(process)
        return process

    def kill(process):
        process.stdout.feed_eof()
        process.stderr.feed_eof()
        killed.put_nowait(process)

    monkeypatch.setattr(live.LocalProcessBackend, "_start_process", start)
    monkeypatch.setattr(live.LocalProcessBackend, "_kill_process", staticmethod(kill))
    async with asyncio.timeout(8):
        run = asyncio.create_task(step(RuntimeContext(stop_event=stop)))
        try:
            first = await started.get()
            await connectors.update(PRESET, enabled=False)
            assert await killed.get() is first
            await connectors.update(PRESET, enabled=True)
            second = await started.get()
        finally:
            stop.set()
            await run
        assert await killed.get() is second
    first.wait.assert_awaited_once()
    second.wait.assert_awaited_once()
    assert not list(tmp_path.rglob(".capture-*"))


async def test_disconnect_notice_recovers_original_recipient_and_source(collector, monkeypatch):
    step, manager, connectors = collector
    stop = asyncio.Event()
    resolve = AsyncMock(side_effect=live.SourceResolutionError("offline"))
    monkeypatch.setattr(live, "resolve_source", resolve)
    full = AsyncMock(return_value={"deliveries": {}, "rejected": {}, "errors": {"proactive_live": "inbox full"}})
    async with asyncio.timeout(5):
        with monkeypatch.context() as patch:
            patch.setattr(manager, "deliver_events", full)
            with pytest.raises(RuntimeError, match="inbox full"):
                await step(RuntimeContext(stop_event=stop), reconnect_delay_seconds=0)
        assert resolve.await_count > 1
        (event,) = full.await_args.kwargs["events"]
        await connectors.update(PRESET, runtime_names=[], name="Renamed")

        async def stop_on_reconnect(_options):
            stop.set()
            await asyncio.Event().wait()

        reconnect = AsyncMock(side_effect=stop_on_reconnect)
        monkeypatch.setattr(live, "resolve_source", reconnect)
        run = asyncio.create_task(step(RuntimeContext(stop_event=stop)))
        try:
            while (await connectors.status(PRESET))["enabled"]:
                await asyncio.sleep(0.01)
            reconnect.assert_not_awaited()
            assert not run.done()
            await connectors.update(PRESET, enabled=True)
            await run
            reconnect.assert_awaited_once()
        finally:
            stop.set()
            await run

    (entry,) = (await manager.runtimes["proactive_live"].inbox.read(state="pending"))["items"]
    assert entry["item"]["id"] == event.id and "reconnect_exhausted" in entry["item"]["description"]
    assert entry["source_ref"]["source_id"] == PRESET and entry["source_ref"]["name"] != "Renamed"
    assert (await connectors.status(PRESET))["pending_delivery_count"] == 0
