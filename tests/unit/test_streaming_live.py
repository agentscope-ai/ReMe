"""Dynamic livestream sources, capture and delivery to the Proactive inbox."""

# pylint: disable=missing-function-docstring,protected-access

import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
from unittest.mock import AsyncMock, Mock
import wave

import httpx
from PIL import Image
import pytest
import pytest_asyncio

from reme.components.proactive.connector import ConnectorManager
from reme.config import resolve_app_config
from reme.schema.speech import ASRResult
from reme.steps.proactive.connector import streaming_live as live
from .proactive_helpers import running_system

pytestmark = pytest.mark.asyncio

ROOM = "https://live.bilibili.com/123"
SECOND_ROOM = "https://live.bilibili.com/456"


@pytest.mark.parametrize(
    "initial,current,ended",
    [("00:01:00", "", True), ("N/A", "00:01:00", True), ("N/A", "N/A", False)],
)
async def test_hls_eof_only_stops_finished_playlists(tmp_path, monkeypatch, initial, current, ended):
    process = Mock(
        returncode=0,
        wait=AsyncMock(return_value=0),
        stdout=asyncio.StreamReader(),
        stderr=asyncio.StreamReader(),
    )

    async def start(_runner, _command, cwd, **_kwargs):
        for i in range(2):
            name = f"window-{i:08d}.mkv"
            (Path(cwd) / name).touch()
            process.stdout.feed_data(f"{name},{i / 100},{(i + 1) / 100}\n".encode())
        process.stdout.feed_eof()
        return process

    process.stderr.feed_data(f"Input #0, hls, from 'live':\n  Duration: {initial}, start: 0\n".encode())
    if initial != "N/A":
        process.stderr.feed_data(b"HTTP error 404 Not Found\n")  # A skipped segment in a completed playlist.
    process.stderr.feed_eof()
    monkeypatch.setattr(live.LocalProcessBackend, "_start_process", start)
    monkeypatch.setattr(live, "_decode_window", AsyncMock(side_effect=lambda *args: args[-1]))
    probe = AsyncMock(return_value=Mock(exit_code=0, stderr=f"  Duration: {current}, start: 0\n".encode()))
    monkeypatch.setattr(live.LocalProcessBackend, "exec_shell", probe)
    options = live._CaptureOptions(uri=ROOM, source_id="room")
    windows = live.capture_windows(options=options, directory=tmp_path)
    first, last = await anext(windows), await anext(windows)
    assert (last - first).total_seconds() == 0.01 and last <= datetime.now(timezone.utc)
    with pytest.raises(live.PlaylistEnded if ended else StopAsyncIteration):
        await anext(windows)
    assert probe.await_count == (initial == "N/A")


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


def audio_window(directory, index):
    stage = directory / ".capture-test" / str(index)
    (stage / "frames").mkdir(parents=True)
    Image.new("RGB", (8, 8), color=(index, 0, 0)).save(stage / "frames/000001.png")
    with wave.open(str(stage / "audio.wav"), "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", ""))
        audio.writeframes(bytes([index]) * 32000)
    return live.CapturedWindow(stage, [0], index, index + 1, datetime.now(timezone.utc))


async def test_capture_continues_during_asr_and_publishes_both_windows(collector, tmp_path, monkeypatch):
    manager, context, connectors = collector
    await manager.create({"agent_type": "event", "agent_name": "alternate"})
    transcribing, second_window = asyncio.Event(), asyncio.Event()

    async def capture(*, directory, options):
        for start in range(2):
            if start == 1:
                await transcribing.wait()
                await connectors.update(options.source_id, runtime_names=["alternate"])
                second_window.set()
            yield audio_window(directory, start)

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


async def test_full_inbox_retries_the_same_clip_without_reopening_the_room(collector, monkeypatch):
    manager, _, connectors = collector
    inbox = manager.runtimes["proactive_live"].inbox

    async def finite_stream(*, directory, **_kwargs):
        yield audio_window(directory, 0)
        raise live.PlaylistEnded("end of playlist")

    capture = Mock(side_effect=finite_stream)
    monkeypatch.setattr(live, "capture_windows", capture)
    async with asyncio.timeout(8):
        with monkeypatch.context() as full:
            full.setattr(inbox, "append", AsyncMock(side_effect=TimeoutError("inbox full")))
            source_id = (await connectors.create(subscription()))["source_id"]
            while "inbox full" not in ((await connectors.status(source_id))["last_error"] or ""):
                await asyncio.sleep(0.01)
        await connectors.tasks[source_id]
    capture.assert_called_once()
    items = (await inbox.read(state="pending"))["items"]
    assert sorted(Path(entry["item"]["paths"][-1]).name for entry in items) == ["failure.json", "segment.json"]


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

    monkeypatch.setattr(live.LocalProcessBackend, "_start_process", start)
    monkeypatch.setattr(live.LocalProcessBackend, "_kill_process", staticmethod(kill))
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
        await connectors.start()
        assert (await started.get())[0] == SECOND_ROOM and not (await connectors.status(first))["enabled"]
        await connectors.update(first, enabled=True)
        assert (await started.get())[0] == ROOM
        await connectors.close()
    assert not list(tmp_path.rglob(".capture-*"))


async def test_disconnect_notice_recovers_original_recipient_and_source(collector, monkeypatch):
    manager, _, connectors = collector
    await manager.create({"agent_type": "event", "agent_name": "alternate"})

    async def resolve(options):
        if options.uri == SECOND_ROOM:
            await asyncio.Event().wait()
        raise live.SourceResolutionError("offline")

    resolve_source = AsyncMock(side_effect=resolve)
    monkeypatch.setattr(live, "resolve_source", resolve_source)
    sibling = (await connectors.create(subscription(SECOND_ROOM)))["source_id"]

    deliver = manager.deliver_events
    delivery = AsyncMock(return_value={"deliveries": {}, "rejected": {}, "errors": {"proactive_live": "inbox full"}})
    monkeypatch.setattr(manager, "deliver_events", delivery)

    async with asyncio.timeout(10):
        source_id = (await connectors.create(subscription()))["source_id"]
        while "inbox full" not in ((status := await connectors.status(source_id))["last_error"] or ""):
            await asyncio.sleep(0.01)
        assert status["pending_delivery_count"] == 1
        assert sum(call.args[0].uri == ROOM for call in resolve_source.await_args_list) > 1
        (event,) = delivery.await_args.kwargs["events"]
        await connectors.update(source_id, runtime_names=[], name="Renamed")
        await connectors.close()

        async def edit_during_recovery(**kwargs):
            await connectors.update(source_id, name="After resume", runtime_names=["alternate"])
            return await deliver(**kwargs)

        delivery.side_effect = edit_during_recovery
        await connectors.start()
        await connectors.tasks[source_id]
    assert (await connectors.status(sibling))["enabled"] and not connectors.tasks[sibling].done()
    (entry,) = (await manager.runtimes["proactive_live"].inbox.read(state="pending"))["items"]
    assert entry["item"]["id"] == event.id and "reconnect_exhausted" in entry["item"]["description"]
    assert entry["source_ref"]["source_id"] == source_id and entry["source_ref"]["name"] == "Live room"
    status = await connectors.status(source_id)
    assert status["pending_delivery_count"] == 0 and "inbox full" not in (status["last_error"] or "")
    await connectors.close()
    await connectors.start()
    status = await connectors.status(source_id)
    assert status["name"] == "After resume" and status["runtime_names"] == ["alternate"]
    assert not status["enabled"] and source_id not in connectors.tasks


async def test_committed_windows_recover_after_asr_is_interrupted(collector, tmp_path, monkeypatch):
    manager, context, connectors = collector
    await manager.create({"agent_type": "event", "agent_name": "alternate"})
    transcribing = asyncio.Event()

    async def capture(*, directory, **_kwargs):
        if not transcribing.is_set():
            for index in range(2):
                yield audio_window(directory, index)
        await asyncio.Event().wait()

    async def block(*_args, **_kwargs):
        transcribing.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(live, "capture_windows", capture)
    asr = Mock(spec=live.BaseASR)
    asr.transcribe.side_effect = block
    context.components["asr"] = {"default": asr}
    inbox = manager.runtimes["proactive_live"].inbox
    async with asyncio.timeout(5):
        request = {**subscription(), "runtime_names": ["proactive_live", "alternate"]}
        source_id = (await connectors.create(request))["source_id"]
        await transcribing.wait()
        while (status := await connectors.status(source_id))["pending_delivery_count"] != 4:
            await asyncio.sleep(0.01)
        await connectors.update(source_id, name="Renamed", runtime_names=[], enabled=False)
        await connectors.close()
        async with ConnectorManager(app_context=context, allowed_providers=[]) as restricted:
            monkeypatch.setattr(restricted, "collection_journal", Mock(side_effect=AssertionError("rescanned history")))
            restored = await restricted.status(source_id)
            assert restored in await restricted.list_sources()
            assert not restored["enabled"] and restored["pending_delivery_count"] == 4
            assert restored["last_collected_at"] == status["last_collected_at"]
        asr.transcribe.side_effect = [ValueError("ASR unavailable"), ASRResult(text="News", model="test")]
        await connectors.start()
        await connectors.update(source_id, enabled=True)
        while (await connectors.status(source_id))["pending_delivery_count"] != 0:
            await asyncio.sleep(0.01)
    entries = (await inbox.read(state="pending"))["items"]
    assert len(entries) == 2 and (await connectors.status(source_id))["enabled"]
    assert {entry["item"]["id"] for entry in entries} == await manager.runtimes["alternate"].inbox.pending_ids()
    statuses = []
    for entry in entries:
        assert entry["source_ref"]["name"] == "Live room"
        segment = tmp_path / entry["item"]["paths"][-1]
        assert (segment.parent / "audio.wav").is_file() and (segment.parent / "frames/000001.png").is_file()
        statuses.append(json.loads((segment.parent / "transcript.json").read_text())["status"])
    assert sorted(statuses) == ["failed", "transcribed"]
