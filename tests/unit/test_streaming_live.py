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

from reme.config import resolve_app_config
from reme.core.context import RuntimeContext
from reme.core.registry import R
from reme.schema.speech import ASRResult
from reme.steps.proactive.data_connectors import streaming_live as live
from .test_proactive_runtime import running_manager

pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture(name="collector")
async def fixture_collector(tmp_path):
    runtimes = [{"agent_name": "proactive_live", "task_description": "Observe."}]
    async with running_manager(tmp_path, runtimes=runtimes) as (manager, context, _):
        step = live.StreamingLiveStep(app_context=context, uri="https://cdn.test/live.m3u8", source_id="demo")
        yield step, manager.inbox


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
    step, inbox = collector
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
    entries = (await inbox.read("proactive_live", state="pending"))["items"]
    assert len(entries) == asr.transcribe.await_count == 2
    for index, entry in enumerate(reversed(entries)):
        event = entry["item"]
        assert event["source"] == "streaming_live" and event["metadata"]["streaming_live"] == "segment"
        (relative,) = event["paths"]
        manifest = tmp_path / relative
        assert manifest.parent.parent == tmp_path / "resource/streaming_live/demo"
        segment = live.StreamingLiveSegment.model_validate_json(manifest.read_text())
        assert (segment.media_start_ms, segment.media_end_ms) == (index * 1000, (index + 1) * 1000)
        with Image.open(manifest.parent / segment.frames[0].path) as image:
            assert image.getpixel((0, 0)) == (index, 0, 0)
        assert (manifest.parent / segment.audio.path).read_bytes() == asr.transcribe.await_args_list[index].args[0]
        transcript = json.loads((manifest.parent / segment.transcript_path).read_text())
        assert transcript["text"] == "News" and transcript["cues"] == [{"start_ms": 10, "end_ms": 500, "text": "News"}]


async def test_stop_reaps_ffmpeg(collector, tmp_path, monkeypatch):
    step, _ = collector
    stop = asyncio.Event()
    process = Mock(returncode=None, stdout=asyncio.StreamReader(), stderr=asyncio.StreamReader(), wait=AsyncMock())

    async def start(*_args, **_kwargs):
        stop.set()
        return process

    def kill(target):
        target.stdout.feed_eof()
        target.stderr.feed_eof()

    monkeypatch.setattr(live.LocalProcessBackend, "_start_process", start)
    monkeypatch.setattr(live.LocalProcessBackend, "_kill_process", staticmethod(kill))
    async with asyncio.timeout(3):
        assert (await step(RuntimeContext(stop_event=stop))).answer["segments"] == 0
    process.wait.assert_awaited_once()
    assert not list(tmp_path.rglob(".capture-*"))


async def test_disconnect_notice_survives_full_inbox(collector, tmp_path, monkeypatch):
    step, inbox = collector
    stop = asyncio.Event()
    resolve = AsyncMock(side_effect=live.SourceResolutionError("offline"))
    monkeypatch.setattr(live, "resolve_source", resolve)

    async def full(*_args, **_kwargs):
        stop.set()
        raise TimeoutError

    async with asyncio.timeout(3):
        with monkeypatch.context() as patch:
            patch.setattr(inbox, "append", full)
            await step(RuntimeContext(stop_event=stop), reconnect_delay_seconds=0)
        assert resolve.await_count > 1
        (pending,) = tmp_path.rglob("pending-failure-proactive_live.json")
        saved = json.loads(pending.read_text())
        stop.clear()

        async def reconnect(_options):
            stop.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(live, "resolve_source", reconnect)
        await step(RuntimeContext(stop_event=stop))

    (entry,) = (await inbox.read("proactive_live", state="pending"))["items"]
    assert entry["item"]["id"] == saved["id"] and entry["item"]["source"] == "streaming_live_status"
    assert not pending.exists()
